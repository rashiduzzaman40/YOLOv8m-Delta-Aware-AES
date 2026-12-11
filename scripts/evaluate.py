"""Optional independent evaluation helper, derived from the original training script."""
import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--project',default='runs/independent_test')
    p.add_argument('--name',default='evaluation')
    a=p.parse_args()
    if not a.weights.is_file() or not a.data.is_file(): p.error('Provide existing trusted weights and dataset YAML')
    import ultralytics
    from ultralytics import YOLO
    if ultralytics.__version__!='8.3.232': raise RuntimeError('Use Ultralytics 8.3.232')
    box=YOLO(str(a.weights)).val(data=str(a.data.resolve()),split='test',imgsz=640,batch=16,device=0,workers=0,plots=True,project=a.project,name=a.name,exist_ok=False).box
    ap={int(i):float(v) for i,v in zip(box.ap_class_index,box.ap50)}
    if set(ap)!={0,1}: raise RuntimeError('Expected both test classes')
    print(json.dumps(dict(precision=float(box.mp),recall=float(box.mr),map50=float(box.map50),map5095=float(box.map),helmet_ap50=ap[0],no_helmet_ap50=ap[1]),indent=2))
if __name__=='__main__': main()
