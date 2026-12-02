import ee
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
tr=[10,0,49850,0,-10,788420]
def rect(i,j):
    x0=tr[2]+tr[0]*(512*j); x1=tr[2]+tr[0]*(512*(j+1))
    y0=tr[5]+tr[4]*(512*i); y1=tr[5]+tr[4]*(512*(i+1))
    return ee.Geometry.Rectangle([x0,min(y0,y1),x1,max(y0,y1)],proj=ee.Projection('EPSG:5070'),geodesic=False)
red=ee.Reducer.count().unweighted()
for (i,j) in [(3,3),(7,7),(0,7),(7,0),(4,0),(4,7),(0,3),(3,0)]:
    c=img.reduceRegion(reducer=red,geometry=rect(i,j),crs='EPSG:5070',crsTransform=tr,maxPixels=100000000,tileScale=4,bestEffort=False).getInfo()
    print(i,j,str(c))
h=img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(),geometry=rect(3,3),crs='EPSG:5070',crsTransform=tr,maxPixels=100000000,tileScale=4,bestEffort=False).getInfo()
print('HKEYS',str(list(h.keys())))
print('HLEN',str(len(h.get('VV'))),'HSUM',str(sum(p[1] for p in h.get('VV'))))
print('HEDGES',str([h.get('VV')[0][0],h.get('VV')[1][0],h.get('VV')[-1][0]]))
