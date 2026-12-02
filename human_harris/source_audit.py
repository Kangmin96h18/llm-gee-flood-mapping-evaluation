"""核对 GEE 计算图只读取指定的两景 Sentinel-1 和县界资产。"""

import hashlib
import json

from config import COUNTY_ID, POST_ID, PRE_ID


def audit_graph(image):
    serialized = image.serialize()
    graph = json.loads(serialized)
    values = graph.get("values", {})
    allowed = {PRE_ID, POST_ID, COUNTY_ID}
    found = set()

    def constant(value):
        if "constantValue" in value:
            return value["constantValue"]
        if "valueReference" in value:
            return constant(values[value["valueReference"]])
        raise ValueError("The data source identifier is not an auditable constant")

    def visit(value):
        if isinstance(value, dict):
            operation = value.get("functionInvocationValue", {})
            name = operation.get("functionName")
            if name == "ImageCollection.load":
                raise ValueError("External collection loading is not allowed")
            if name == "Image.load":
                identifier = constant(operation["arguments"]["id"])
                if identifier not in allowed:
                    raise ValueError("Unexpected image data source: " + str(identifier))
                found.add(identifier)
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(graph)
    if found != allowed:
        raise ValueError("The computation must contain exactly the two scenes and county asset")
    return {"status": "PASS", "data_policy": "S1_SCENES_AND_COUNTY_ONLY", "source_asset_ids": sorted(found),
            "external_water_products": [], "graph_sha256": hashlib.sha256(serialized.encode()).hexdigest()}
