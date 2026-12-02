"""B34 return-shape transport; no answers, task fixtures, or evaluator paths."""
import copy
CD_FIELDS=('status','mean','std','threshold')

def cd_mapping(value):
    if isinstance(value,dict) and set(dict.keys(value))==set(CD_FIELDS):
        return {k:dict.__getitem__(value,k) for k in CD_FIELDS}
    if isinstance(value,(tuple,list)) and len(value)==4:
        return dict(zip(CD_FIELDS,value))
    raise ValueError('pure-function return fields')

def pack_return(value):
    kind='dict' if isinstance(value,dict) else 'tuple' if isinstance(value,tuple) else 'list' if isinstance(value,list) else 'other'
    data=dict(dict.items(value)) if kind=='dict' else list(value) if kind in ('tuple','list') else value
    return {'kind':kind,'python_type':type(value).__module__+'.'+type(value).__qualname__,'value':data}

def unpack_return(envelope):
    kind=envelope['kind'];value=envelope['value']
    if kind=='tuple':
        if not isinstance(value,list):raise ValueError('invalid tuple transport')
        return tuple(value)
    if kind=='list' and not isinstance(value,list):raise ValueError('invalid list transport')
    if kind=='dict' and not isinstance(value,dict):raise ValueError('invalid dict transport')
    if kind not in ('tuple','list','dict','other'):raise ValueError('invalid return transport kind')
    return value

def restore_return(natural,forced_mapping):
    """Build using the local natural object's class, preserving dict subclasses."""
    mapping=cd_mapping(forced_mapping)
    if isinstance(natural,dict):
        result=copy.copy(natural)
        dict.clear(result)
        for key,value in mapping.items():dict.__setitem__(result,key,value)
        return result
    values=[mapping[k] for k in CD_FIELDS]
    if type(natural) is tuple:return tuple(values)
    if isinstance(natural,list):
        result=copy.copy(natural);result[:]=values;return result
    if isinstance(natural,tuple):
        # Named tuples have a positional constructor; ordinary tuple subclasses
        # generally accept an iterable. Reject unsupported construction explicitly.
        return type(natural)(*values) if hasattr(natural,'_fields') else type(natural)(values)
    raise ValueError('unsupported original CD return type')
