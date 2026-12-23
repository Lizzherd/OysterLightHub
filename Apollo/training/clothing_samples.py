"""ATR clothing probe. Fit only a late fusion head, never the pretrained encoders.
Data stay local. ATR itself may overlap pretraining of the clothing parser.
This experiment evaluates a new decision rule, not generalization to cosplay.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from inference import Models,cv,np
from PIL import Image
import pyarrow.parquet as pq

SOURCE={'train': ('train-00000-of-00002.parquet','bbda2f07f8367d65545d4943ecaa13aeec01ac9c60fa77fc1ae7f981ec1592d1',640),
        'validation': ('validation-00000-of-00001.parquet','a873c845417db2a8e6cc954a645f9e1723c7a6f30dbf046485dbda7779fc9568',160),
        'test': ('test-00000-of-00001.parquet','708ac0d81c228c5bfd4664479f5557ca503dbb471c35c9bf9b0c85acaf20dc5e',200)}
PROTOCOL="ATR-fusion/v1"
# Left and right are not comparable in a reflected view. Combine paired labels.
MAPPING=np.array([0,1,2,3,4,5,6,7,8,9,9,10,11,11,12,12,13,14],dtype=np.uint8)


def select(folder,partition):
    fn,checksum,limit=SOURCE[partition]
    path=folder/fn
    import hashlib
    with path.open('rb')as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=checksum:raise ValueError('Use the ATR files pinned in README')
    reader=pq.ParquetFile(path)
    rng=np.random.default_rng(743)
    indices=set(rng.choice(reader.metadata.num_rows,limit,replace=False))
    start=0
    for batch in reader.iter_batches(batch_size=64):
        for i,data in enumerate(batch.to_pylist(),start):
            if i in indices:yield data
        start+=len(batch)


def main():
    import inference
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    inference.THREADS=max(1,args.threads)
    model=Models()
    seen=set()
    for group in ('test','validation','train'):
        done=0
        for row in select(args.source,group):
            photo=row['pixel_values']['bytes']
            rgb=np.asarray(Image.open(BytesIO(photo)).convert('RGB'))
            key=sha256(rgb.tobytes()).hexdigest()
            if key in seen:continue
            seen.add(key)
            done+=1
            dest=args.cache/(key+'.npz')
            if dest.exists():continue
            # Use identical normalized predictions to the live person parser.
            hum=model.run('human',rgb,(384,576))[0]
            flip=model.run('human',np.ascontiguousarray(rgb[:,::-1]),(384,576))[0]
            hum=(hum+flip[:,:,::-1])/2
            gear=model.run('clothes',rgb,(512,512))[0]
            w,h=128,176
            raster=np.asarray(Image.open(BytesIO(row['label']['bytes'])).resize((w,h),Image.Resampling.NEAREST))
            if raster.ndim!=2 or raster.max()>17:raise ValueError('Unexpected ATR palette')
            # Draw a uniform pixel sample before looking at any predictions.
            rng=np.random.default_rng(int(key[:12],16))
            points=rng.choice(w*h,2048,replace=False)
            x=np.stack([cv.resize(t,(w,h)).ravel()[points] for z in (hum,gear) for t in z],axis=1)
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb')as f:
                np.savez_compressed(f,x=x.astype(np.float16),y=MAPPING[raster.ravel()[points]],
                                    split=group,protocol=PROTOCOL)
            tmp.replace(dest)
            if done%100==0:print(group,done,flush=True)
        print(group,'accepted',done,flush=True)


if __name__=='__main__':main()
