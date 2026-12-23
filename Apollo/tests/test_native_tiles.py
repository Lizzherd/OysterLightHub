"""No photographs, neural weights or live services are needed for these tests."""
from pathlib import Path
import sys
from threading import Lock
import time
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from tile_inference import grid, parallel, Evidence
from tile_votes import collect, Votes, blend, Window, OBJECTS
from tile_fusion import refine, refine_window, Atlas, adjust_ids, zoom_crop, pack, decode_report
from face_views import reconcile, view
from labels import FACE


def node(i,label,kind,parent=0):
    return {'id':i,'kind':kind,'label':label,'parent':parent}


NODES=[node(1,'人物','person'),node(2,'面部','part',1),node(3,'眼睛','part',1),
       node(4,'眼睛','part',1),node(5,'人物','person'),node(6,'面部','part',5),
       node(7,'树木','scene'),node(8,'天空','scene'),node(9,'眼镜','part',1)]


class KnownDetector:
    """Apply the same per-pixel rule at every scale and tile origin."""
    def predict(self,rgb,person_hint):
        z=rgb[:,:,0]*0
        return Evidence(rgb[:,:,0]%7,z+205,z,z,rgb[:,:,1]%23,z+164,rgb[:,:,2]%8,z+178,person_hint,0)


class TileTests(unittest.TestCase):
    def test_exact_coverage_even_at_borders(self):
        for w,h in [(2,7),(1024,1024),(1025,1030),(2011,1337),(649,3641),(7479,4988)]:
            jobs=grid(w,h)
            for start,size,total in [('x','w',w),('y','h',h)]:
                axis=np.zeros(total,bool)
                for tile in jobs:
                    l,n=getattr(tile,start),getattr(tile,size)
                    self.assertLessEqual(l+n,total)
                    axis[l:l+n]=True
                self.assertTrue(axis.all())
            if w==7479:self.assertEqual(len(jobs),70)
        for args in [(0,1),(30,-1),(12,4,8,0),(100,80,20,11)]:
            with self.assertRaises(ValueError):grid(*args)

    def test_workers_are_bounded_ordered_and_stop_on_failure(self):
        progress=[0,0]
        lock=Lock()
        def worker(n):
            with lock:
                progress[0]+=1
                progress[1]=max(progress)
            time.sleep(.002*(4-n%4))
            with lock:progress[0]-=1
            return n
        self.assertEqual(list(parallel(range(30),worker,3)),list(range(30)))
        self.assertLessEqual(progress[1],3)
        with self.assertRaises(ValueError):list(parallel([1],worker,4))
        with self.assertRaises(ZeroDivisionError):list(parallel([1,0,2],lambda x:1/x,2))

    def test_actual_vote_grid_serial_and_parallel_agree(self):
        im=np.random.default_rng(878).integers(0,255,(180,389,3),np.uint8)
        people=im[:,:,0]==1
        a,report=collect(im,people,KnownDetector(),1,80,25)
        b,second=collect(im,people,KnownDetector(),3,80,25)
        self.assertEqual(report['pixels'],180*389)
        self.assertGreater(report['overlapPixels'],0)
        self.assertEqual(second['pixels'],report['pixels'])
        for x,y in zip(vars(a).values(),vars(b).values()):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(a.part,im[:,:,2]%8)
        np.testing.assert_array_equal(a.material,im[:,:,1]%23)

    def test_votes_never_average_class_numbers(self):
        w=Window(0,0,2,2)
        pieces=[]
        for kid,score in [(6,122),(22,182),(6,122),(0,255)]:
            v=Votes.allocate(2,2)
            v.owner[:]=kid
            v.owner_q[:]=score
            pieces.append((w,v,np.ones((2,2),np.float32)))
        result=Votes.allocate(2,2)
        summary={'pixels':0,'overlapPixels':0,'disputedPixels':0}
        blend(w,pieces,result,summary)
        self.assertTrue(np.all(result.owner==6))
        self.assertTrue(np.all(result.owner_q==61))
        self.assertEqual(summary['disputedPixels'],4)
        with self.assertRaises(ValueError):blend(w,[],result,summary)

    def test_native_projection_window_has_no_seams(self):
        wide=Votes.allocate(47,27)
        wide.owner[:]=np.arange(27*47,dtype=np.int32).reshape(27,47)%255
        full=zoom_crop(wide,(0,0,229,156),229,156)
        a=zoom_crop(wide,(0,0,77,156),229,156)
        b=zoom_crop(wide,(77,0,229,156),229,156)
        np.testing.assert_array_equal(full.owner,np.hstack([a.owner,b.owner]))

    def test_block_fusion_exactly_matches_whole_image(self):
        h,w=223,405
        atlas=Atlas(NODES)
        base=np.zeros((h,w,3),np.uint8)
        base[:,:102,0]=1
        base[:,102:166,0]=5
        base[:,166:249,0]=7
        base[:,249:,0]=8
        base[40:155,20:94,1]=2
        base[72:90,30:43,1]=3
        base[72:90,69:82,1]=4
        base[40:83,109:142,1]=6
        rgb=np.random.default_rng(701).integers(0,256,(h,w,3),np.uint8)
        votes,aux=Votes.allocate(w,h),Votes.allocate(91,54)
        for v in [votes,aux]:
            v.owner.fill(OBJECTS.index('天空'))
            v.owner_q.fill(201)
            v.material.fill(33)
            v.material_q.fill(205)
        raw,tentative,metrics=refine(rgb,base,votes,aux,atlas,4,1024)
        patches,details,local=refine(rgb,base,votes,aux,atlas,4,73)
        np.testing.assert_array_equal(raw,patches)
        np.testing.assert_array_equal(tentative,details)
        self.assertEqual(metrics,local)
        self.assertGreater(metrics['boundaryPixels'],0)
        self.assertTrue(np.all(raw[base[:,:,1]==3,1]==3))
        self.assertTrue(np.all(raw[base[:,:,1]==4,1]==4))
        self.assertFalse(np.any((raw[:,:,1]!=0)&(atlas.parent[raw[:,:,1]]!=raw[:,:,0])))
        self.assertFalse(np.any((base[:,:,0]==1)&(raw[:,:,0]==5)))
        np.testing.assert_array_equal(raw,decode_report({'mask':pack(raw)}))

    def test_ambiguous_same_class_abstains(self):
        ids=np.array([[1,1,0,0,0,5,5]],np.uint8)
        v=np.full_like(ids,OBJECTS.index('人物'))
        fixed=adjust_ids(ids,v,Atlas(NODES).category,ids==0,2)
        self.assertEqual(fixed.tolist(),[[1,1,1,0,5,5,5]])

    def test_no_single_scale_transfer_across_a_person_part(self):
        base=np.zeros((20,18,3),np.uint8)
        base[:,:10,0]=1
        base[:,10:,0]=5
        base[4:15,6:10,1]=3
        atlas=Atlas(NODES)
        votes=Votes.allocate(18,20)
        im=np.zeros_like(base)
        with patch('tile_fusion.align',lambda arr,*args:np.full_like(arr,5)):
            out,_=refine_window(im,base,votes,None,atlas,4)
        np.testing.assert_array_equal(base,out)


class FaceTests(unittest.TestCase):
    def test_boundary_with_strong_agreement_only(self):
        pixels=np.zeros((50,82,3),np.uint8)
        pixels[:,:]=(1,2,23)
        pixels[:,43:]=(5,6,14)
        pixels[15:25,5:13,1]=3
        pixels[15:25,32:42,1]=4
        pixels[16:23,30:31,1]=9
        input_copy=pixels.copy()
        labels=np.full((50,82),FACE.index('眼睛'),np.uint8)
        q=np.full(labels.shape,.97,np.float32)
        radius=4
        self.assertEqual(reconcile(pixels,NODES,1,labels,q,labels,q*.1,radius,q>0),0)
        self.assertEqual(reconcile(pixels,NODES,1,labels,q,labels*0,q,radius,q>0),0)
        self.assertGreater(reconcile(pixels,NODES,1,labels,q,labels,q,radius,q>0),0)
        np.testing.assert_array_equal(pixels[:,43:],input_copy[:,43:])
        self.assertTrue(np.all(pixels[input_copy[:,:,1]==9,1]==9))
        self.assertTrue(np.all(pixels[pixels[:,:,1]!=input_copy[:,:,1],2]==0))
        self.assertEqual(pixels[19,14,1],3)
        self.assertEqual(pixels[19,31,1],4)
        self.assertEqual(pixels[19,22,1],2)

    def test_centered_view_clips_without_allocating_full_square(self):
        class Mock:
            def face_scores(_,sq):
                self.assertEqual(sq.shape,(512,512,3))
                z=np.zeros((19,512,512),np.float32)
                z[1]=8
                return z
        rgb=np.zeros((140,150,3),np.uint8)
        label,q=view(Mock(),rgb,(10,20,710,751,.9),1.1,(0,0,48,44))
        self.assertEqual(label.shape,(44,48))
        self.assertTrue((label==1).all()and(q>.95).all())


if __name__=='__main__':
    unittest.main()
