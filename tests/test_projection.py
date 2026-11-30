import numpy as np
import pandas as pd
import h5py
import pytest
from lcsr.projection import spatial_profiles,read_spots

@pytest.mark.parametrize('backend,key',[('SGK','P_spot_given_gene'),('GSS','GSS')])
def test_h5_and_long_uniform_fallback(tmp_path,backend,key):
    spots=pd.DataFrame({'spot':['s1','s2','s3'],'annotation':['A','A','B'],'x':[0,1,2],'y':[0,0,0]})
    # HDF5 spot ordering differs from the spot table. g2 is zero, g3 absent.
    raw=np.array([[3.,1.,0.],[0.,0.,0.]])
    with h5py.File(tmp_path/'k.h5','w') as h:
        dt=h5py.string_dtype();h.create_dataset('genes',data=['g1','g2'],dtype=dt);h.create_dataset('spots',data=['s3','s1','s2'],dtype=dt);h[key]=raw
    pd.DataFrame({'gene':np.repeat(['g1','g2'],3),'spot':np.tile(['s3','s1','s2'],2),'GSS':raw.ravel()}).to_csv(tmp_path/'k.tsv',sep='\t',index=False)
    result=[]
    for p in ['k.h5','k.tsv']:
        a,g,m,f=spatial_profiles(tmp_path/p,backend,spots,['g1','g2','g3'],[8,3,6]); assert a==['A','B']; np.testing.assert_allclose(g,[[.25,.75],[2/3,1/3],[2/3,1/3]]);np.testing.assert_allclose(m,[5,3,9]);assert f.tolist()==[False,True,True];result.append(m)
    np.testing.assert_array_equal(*result)

def test_duplicate_spot_is_rejected(tmp_path):
    pd.DataFrame({'spot':['a','a'],'annotation':['A','A'],'x':[1,2],'y':[0,1]}).to_csv(tmp_path/'spot.tsv',sep='\t',index=False)
    with pytest.raises(ValueError,match='duplicate'):read_spots(tmp_path/'spot.tsv')

def test_invalid_negative_weight(tmp_path):
    s=pd.DataFrame({'spot':['s'],'annotation':['A'],'x':[0],'y':[0]});pd.DataFrame({'gene':['g'],'spot':['s'],'GSS':[-1.]}).to_csv(tmp_path/'k.tsv',sep='\t',index=False)
    with pytest.raises(ValueError,match='Negative'):spatial_profiles(tmp_path/'k.tsv','GSS',s,['g'],[1.])
