"""Step 3 of the data pipeline: add stigma points -> datasets/tip_crops_v2.

    python data/add_stigma_points.py --base datasets/anther_crops_v1 \
        --annotations datasets/annotations/tips_final --output datasets/tip_crops_v2 \
        --stigma-review-complete

Add reviewed CVAT stigma points to the existing anther crop dataset.

Original crops, splits, geometry and anther heatmap values are preserved.
CVAT source-image coordinates are converted using each crop's saved geometry.
"""
import argparse
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find lilycascade/

import numpy as np
from PIL import Image,ImageDraw
from lilycascade.training import CHANNELS


def read_xml(folder):
    files=sorted(folder.rglob('*.xml')) if folder.is_dir() else [folder]
    if not files:raise ValueError('No annotation XML found')
    entries={}
    for file in files:
        for image in ET.parse(file).getroot().findall('image'):
            name=Path(image.attrib['name'].replace('\\','/')).name
            size=[int(image.attrib['width']),int(image.attrib['height'])]
            points={c:[] for c in CHANNELS}
            for shape in image.findall('points'):
                label=shape.attrib['label']
                if label not in CHANNELS:raise ValueError(f'Unexpected point label {label!r} in {name}')
                for pair in shape.attrib['points'].split(';'):
                    x,y=map(float,pair.split(','))
                    if not (math.isfinite(x) and math.isfinite(y) and 0<=x<size[0] and 0<=y<size[1]):
                        raise ValueError(f'Invalid point {pair} in {name}')
                    points[label].append([x,y])
            for value in points.values():value.sort()
            value={'size':size,'points':points}
            if name in entries and entries[name]!=value:
                raise ValueError(f'Conflicting repeated image {name}; use one final export per task')
            entries[name]=value
    return entries,files


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True,help='Existing anther_crops_v1 folder')
    p.add_argument('--annotations',type=Path,required=True,help='Final CVAT XML or folder of XML exports')
    p.add_argument('--output',type=Path,required=True,help='New folder; existing folders are never overwritten')
    review=p.add_mutually_exclusive_group(required=True)
    review.add_argument('--stigma-review-complete',action='store_true',help='Explicitly assert every exported image has been reviewed for stigmas, including zero-point images')
    review.add_argument('--reviewed-stigmas',type=Path,help='Optional partial-review mode: text file with one reviewed source filename per line')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    manifest_path=args.base/'manifest.json'
    base=json.loads(manifest_path.read_text())
    if base['target_channels']!=['anther_tip']:raise ValueError('Expected original anther-only dataset')
    entries,xmls=read_xml(args.annotations)
    sources={}
    split_hashes={}
    for record in base['samples']:
        name=record['source_image']
        expected=(record['split'],record['source_wh'],record['source_sha256'])
        if name in sources and sources[name]!=expected:raise ValueError(f'Conflicting base source {name}')
        sources[name]=expected
        split_hashes.setdefault(record['split'],set()).add(record['source_sha256'])
    splits=list(split_hashes)
    for i,a in enumerate(splits):
        for b in splits[i+1:]:
            if split_hashes[a]&split_hashes[b]:raise ValueError(f'Source image leakage between {a} and {b}')
    unknown=set(entries)-set(sources)
    if unknown:raise ValueError(f'XML has images outside the frozen base dataset: {sorted(unknown)[:8]}')
    backgrounds={r['source_image'] for r in base['samples'] if r['kind']=='background'}
    if any(entries.get(n,{}).get('points',{}).get('stigma_tip',[]) for n in backgrounds):
        raise ValueError('Stigma point in a previously background-only image; review the lily dataset first')
    reviewed=set(entries)|backgrounds if args.stigma_review_complete else {
        x.strip() for x in args.reviewed_stigmas.read_text().splitlines() if x.strip()}
    reviewed |= backgrounds
    if reviewed-set(sources) or reviewed-set(entries)-backgrounds:raise ValueError('Reviewed list contains unknown/unexported images')
    if args.stigma_review_complete and set(sources)-set(entries)-backgrounds:
        raise ValueError(f'Missing XML image entries: {sorted(set(sources)-set(entries)-backgrounds)[:8]}')
    for name,entry in entries.items():
        if entry['size']!=sources[name][1]:raise ValueError(f'Source size mismatch: {name}')
    # If the new XML includes anthers, verify that none were accidentally edited.
    old={name:{} for name in sources}
    for record in base['samples']:
        for index,point in zip(record['source_point_indices'],record['source_points_xy']):
            old[record['source_image']][index]=point
    for name,entry in entries.items():
        incoming=entry['points']['anther_tip']
        if incoming:
            available=list(old[name].values())
            if len(incoming)!=len(available):raise ValueError(f'Anther count changed in {name}; original annotations are preserved, resolve export conflict first')
            for point in incoming:
                j=min(range(len(available)),key=lambda i:math.dist(point,available[i]))
                if math.dist(point,available[j])>.05:raise ValueError(f'Anther position changed in {name}')
                available.pop(j)
    size=base['image_size'];sigma=base['sigma'];yy,xx=np.mgrid[:size,:size]
    plans=[];covered={name:set() for name in sources}
    for original in base['samples']:
        record=dict(original);name=record['source_image'];known=name in reviewed
        raw=entries.get(name,{}).get('points',{}).get('stigma_tip',[]) if known else []
        left,top,right,bottom=record['crop_xyxy'];px,py=record['padding_xy'];sx,sy=record['scale_xy']
        stigma=[]
        for i,(x,y) in enumerate(raw):
            if left<=x<right and top<=y<bottom:
                stigma.append([(x-left)*sx+px,(y-top)*sy+py]);covered[name].add(i)
        target=np.zeros((2,size,size),dtype=np.float32)
        anther=np.load(args.base/original['heatmap'],allow_pickle=False)
        if anther.shape!=(size,size) or not np.isfinite(anther).all() or anther.min()<0 or anther.max()>1:
            raise ValueError(f'Bad original heatmap: {record["id"]}')
        target[0]=anther
        for x,y in stigma:
            target[1]=np.maximum(target[1],np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma*sigma)).astype(np.float32))
        with Image.open(args.base/record['image']) as image:
            if image.size!=(size,size):raise ValueError('Bad original crop size')
        record['points_xy']=[original['points_xy'],stigma]
        record['channel_reviewed']=[True,known]
        # Keep old provenance explicitly; channel-specific points are now above.
        record['anther_source_point_indices']=record.pop('source_point_indices')
        record['anther_source_points_xy']=record.pop('source_points_xy')
        plans.append((record,target))
    for name in reviewed:
        if len(covered[name])!=len(entries.get(name,{}).get('points',{}).get('stigma_tip',[])):
            raise ValueError(f'Stigma point outside every existing crop: {name}; review the lily boxes before building')
    args.output.mkdir(parents=True)
    cards=[];records=[]
    for record,target in plans:
        for key in ('image','heatmap'):(args.output/record[key]).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(args.base/record['image'],args.output/record['image'])
        np.save(args.output/record['heatmap'],target)
        review_path=Path('review')/(record['id']+'.jpg');(args.output/review_path).parent.mkdir(exist_ok=True)
        with Image.open(args.output/record['image']) as opened:image=opened.convert('RGB')
        canvas=Image.new('RGB',(size*2,size));canvas.paste(image,(0,0));marked=image.copy();draw=ImageDraw.Draw(marked)
        for c,color in enumerate(('yellow','cyan')):
            for x,y in record['points_xy'][c]:draw.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='black')
        canvas.paste(marked,(size,0));canvas.save(args.output/review_path)
        caption=f"{record['id']} | {record['split']} | anthers {len(record['points_xy'][0])}, stigmas {len(record['points_xy'][1])} | stigma reviewed={record['channel_reviewed'][1]}"
        cards.append(f'<figure><img loading="lazy" src="{review_path.as_posix()}"><figcaption>{html.escape(caption)}</figcaption></figure>')
        records.append(record)
    stats={}
    for split in splits:
        rows=[r for r in records if r['split']==split]
        stats[split]={'samples':len(rows),'reviewed_crops':{c:sum(r['channel_reviewed'][i] for r in rows) for i,c in enumerate(CHANNELS)},
                      'point_instances':{c:sum(len(r['points_xy'][i]) for r in rows) for i,c in enumerate(CHANNELS)}}
    output={'schema_version':2,'target_channels':CHANNELS,'image_size':size,'sigma':sigma,'crop_margin':base['crop_margin'],
            'base_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'annotation_sources':[{'path':str(f.resolve()),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in xmls],
            'target_policy':'All reviewed visible class points inside each crop; overlap can repeat source points across crops within the same split.',
            'statistics':stats,'samples':records}
    (args.output/'manifest.json').write_text(json.dumps(output,indent=2))
    (args.output/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>Two-channel target review</title><style>body{font:16px system-ui}figure{display:inline-block;width:520px;vertical-align:top}img{max-width:100%}figcaption{overflow-wrap:anywhere}</style><h1>Yellow: anther; cyan: stigma</h1><p>Left: unchanged training crop. Right: point alignment. Repeated points in overlapping crops are expected; these crops remain in the same split.</p>'+''.join(cards))
    print(json.dumps(stats,indent=2));print('Open:',args.output/'review.html')


if __name__=='__main__':main()
