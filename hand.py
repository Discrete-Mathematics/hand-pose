import time
import argparse
from pathlib import Path
from collections import deque, Counter
import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent
FINGERS = [[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[17,0]]
COLORS = [(95,180,253),(106,226,157),(231,213,82),(255,151,122),(216,139,241),(174,180,187)]

def gesture(p):
    norm = np.linalg.norm
    palm = norm(p[9]-p[0])
    if palm < 1e-6:
        return "Other"
    def extended(t):
        a,b = p[t-2]-p[t-3],p[t]-p[t-2]
        return a@b > .48*norm(a)*norm(b) and norm(p[t]-p[0])>1.16*norm(p[t-2]-p[0])
    i,m,r,l = [extended(t) for t in (8,12,16,20)]
    if m and r and l and norm(p[4]-p[8]) < .46*palm and not i:
        return "OK"
    if i and m and r and l:
        return "Paper"
    if i and m and not r and not l:
        return "Scissors"
    if not any([i,m,r,l]) and all(norm(p[t]-p[0])<1.38*palm for t in (8,12,16,20)):
        return "Rock"
    return "Other"

def detector(video=False,num_hands=1):
    v=mp.tasks.vision
    opts=v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=(ROOT/'hand_landmarker.task').read_bytes()),
        running_mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE,
        num_hands=int(num_hands),min_hand_detection_confidence=.4,min_hand_presence_confidence=.4)
    return v.HandLandmarker.create_from_options(opts)

def select_primary_hand_index(uv_list):
    if len(uv_list)<=1:
        return 0
    best_idx,best_score=0,-1.0
    for idx,uv in enumerate(uv_list):
        span=np.ptp(uv[:,:2],axis=0)
        area=float(max(span[0]*span[1],1e-6))
        center=uv[:,:2].mean(axis=0)
        dist=float(np.linalg.norm(center-0.5))
        score=area*max(0.25,1.0-0.35*dist)
        if score>best_score:
            best_score=score
            best_idx=idx
    return best_idx

def infer_with_handedness(model,frame,ms=None):
    img=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    res=model.detect(img) if ms is None else model.detect_for_video(img,ms)
    if not res.hand_landmarks:
        return None,None,None
    def xyz(row):
        return np.array([[t.x,t.y,t.z] for t in row])
    uvs=[xyz(row) for row in res.hand_landmarks]
    pick=select_primary_hand_index(uvs)
    handed='Right'
    if getattr(res,'handedness',None) and pick<len(res.handedness) and res.handedness[pick]:
        handed=res.handedness[pick][0].category_name or 'Right'
    return uvs[pick],xyz(res.hand_world_landmarks[pick]),handed

def infer(model,frame,ms=None):
    uv,p,_=infer_with_handedness(model,frame,ms)
    return uv,p

def bones(im,xy):
    for ids,c in zip(FINGERS,COLORS):
        cv2.polylines(im,[xy[ids]],False,c,3,cv2.LINE_AA)
    for i,pt in enumerate(xy):
        cv2.circle(im,pt,6 if i in (4,8,12,16,20) else 4,(245,249,250),-1,cv2.LINE_AA)

def label(im,msg,x,y,scale=.6,color=(230,240,244)):
    cv2.putText(im,msg,(x,y),cv2.FONT_HERSHEY_DUPLEX,scale,color,1,cv2.LINE_AA)

def view(frame,uv,p,name,yaw,fps,smooth=True,front=False,auto=True):
    im=np.full((640,1200,3),(37,27,18),np.uint8)
    h,w=frame.shape[:2]
    k=min(720/w,480/h)
    a,b=round(w*k),round(h*k)
    x,y=24+(720-a)//2,92+(480-b)//2
    im[y:y+b,x:x+a]=cv2.resize(frame,(a,b))
    label(im,'HAND POSE    /    MONOCULAR RGB',24,48,.74)
    label(im,'3D   /   21 JOINTS',790,48,.71,(146,229,175))
    label(im,f'{fps:.1f} FPS',625,48)
    if p is not None:
        bones(im[y:y+b,x:x+a],np.rint(uv[:,:2]*[a,b]).astype(np.int32))
        if front:
            R=np.eye(3)
        else:
            c,s=np.cos(yaw),np.sin(yaw)
            R=np.array([[c,0,s],[.32*s,.947,-.32*c],[-.947*s,.32,.947*c]])
        v=(p-p.mean(axis=0))@R.T
        scale=173/max(.08,np.abs(v[:,:2]).max())
        bones(im,np.rint(v[:,:2]*scale+[976,300]).astype(np.int32))
        for ax,t,col in zip(R.T,'XYZ',COLORS):
            to=tuple(np.int32([815,475]+ax[:2]*38))
            cv2.arrowedLine(im,(815,475),to,col,2)
            label(im,t,*to,.42,col)
    label(im,name,810,555,1.08,(138,232,182))
    o_tag='ON' if auto else 'OFF'
    f_tag='ON' if front else 'OFF'
    s_tag='ON' if smooth else 'OFF'
    label(im,f'A/D rotate  Space/R orbit:{o_tag}  F front:{f_tag}  S smooth:{s_tag}  Q quit',24,615,.51)
    return im

def _load_gesture_classifier():
    wdir=ROOT/'weights'
    if (wdir/'gesture_gcn.onnx').exists() or (wdir/'gesture_gcn_numpy.npz').exists():
        try:
            from models.hand_gcn import GestureClassifier
            clf=GestureClassifier(wdir)
            print(f'已加载 Hand-GCN 手势模型（后端: {clf.backend}）')
            return clf
        except Exception as exc:
            print(f'[提示] Hand-GCN 加载失败，回退至几何规则: {exc}')
    return None

def run(src,gpu=False,bone_mm=None,views=5,ckpt=None,smooth=True,front=False):
    from filters import OneEuroFilter
    if gpu:
        from precision import Pose,calibrate
        estimator=Pose(ckpt_path=ckpt)
    clf=_load_gesture_classifier()
    cam=src.isdigit()
    cap=cv2.VideoCapture(int(src) if cam else src)
    if not cap.isOpened():
        raise RuntimeError("无法打开视频源，请检查摄像头权限、占用或设备编号")
    names=deque(maxlen=5)
    last=-1
    yaw=0.0 if front else .58
    auto=not front
    # 单位匹配的逐关节 OneEuroFilter：2D 为归一化 UV 坐标 [0,1]，3D 为米制坐标
    f2d=OneEuroFilter(min_cutoff=1.5,beta=2.0)
    f3d=OneEuroFilter(min_cutoff=1.0,beta=10.0)
    active_handed=None
    pending_handed=None
    pending_count=0
    ema_probs=None
    stable_name='No hand'
    exit_conf=0.42
    start=prev=time.monotonic()
    fps=0
    try:
        with detector(True,num_hands=2) as model:
            while True:
                ok,frame=cap.read()
                if not ok:
                    if cam: raise RuntimeError("无法读取摄像头")
                    break
                if cam: frame=cv2.flip(frame,1)
                now=time.monotonic()
                dt=max(.001,now-prev)
                last=max(last+1,int((now-start)*1000))
                uv,p,handed=infer_with_handedness(model,frame,last)
                if p is None:
                    names.clear()
                    f2d.reset()
                    f3d.reset()
                    active_handed=None
                    pending_handed=None
                    pending_count=0
                    ema_probs=None
                    stable_name='No hand'
                else:
                    # 左右手标签 2 帧防抖确认：过滤侧手/握拳单帧 handedness 跳变，真实换手时重置滤波器防镜像塌缩
                    if active_handed is None:
                        active_handed=handed
                        pending_handed=None
                        pending_count=0
                    elif handed==active_handed:
                        pending_handed=None
                        pending_count=0
                    else:
                        if handed==pending_handed:
                            pending_count+=1
                        else:
                            pending_handed=handed
                            pending_count=1
                        if pending_count>=2:
                            active_handed=handed
                            pending_handed=None
                            pending_count=0
                            f2d.reset()
                            f3d.reset()
                            ema_probs=None
                    # 先对 2D 关键点滤波再计算 WiLoR 裁剪框，消除 2D 框高频抖动向 3D 推理传导
                    if smooth:
                        uv=f2d(uv,now)
                    need_flip=(active_handed=='Left')
                    if gpu:
                        xy=uv[:,:2]*[frame.shape[1],frame.shape[0]]
                        center=(xy.min(0)+xy.max(0))/2
                        k=256/max(32,1.55*np.ptp(xy,axis=0).max())
                        mat=np.column_stack((np.eye(2)*k,128-center*k))
                        crop=cv2.warpAffine(frame,mat,(256,256))
                        # WiLoR 默认建模右手：无论是否镜像，只要画面里看起来是左手就先水平翻成右手
                        p_canon=estimator.predict(cv2.flip(crop,1) if need_flip else crop,views=views)
                        if bone_mm is not None:
                            p_canon=calibrate(p_canon,bone_mm/1000)
                        p=p_canon.copy()
                        if need_flip:
                            p[:,0]*=-1
                    # 先对 3D 骨架做逐关节防抖滤波，再送入手势分类器，保证渲染与分类共享低噪骨架
                    if smooth:
                        p=f3d(p,now)
                    p_canon=p.copy()
                    if need_flip:
                        p_canon[:,0]*=-1
                    if clf is not None:
                        probs=clf.predict_proba(p_canon)
                        ema_probs=probs if ema_probs is None else 0.45*probs+0.55*ema_probs
                        idx=int(np.argmax(ema_probs))
                        conf=float(ema_probs[idx])
                        top_name=clf.classes[idx]
                        if top_name == 'Other':
                            stable_name='Other'
                        elif conf >= clf.min_conf:
                            stable_name=top_name
                        elif stable_name in clf.classes and stable_name != 'Other' and float(ema_probs[clf.classes.index(stable_name)]) >= exit_conf:
                            pass
                        else:
                            stable_name='Other'
                    else:
                        names.append(gesture(p_canon))
                if p is None:
                    name='No hand'
                elif clf is not None:
                    name=stable_name
                else:
                    name=Counter(reversed(names)).most_common(1)[0][0] if names else 'No hand'
                if auto:yaw+=.55*min(dt,.1)
                fps=.88*fps+.12/dt
                prev=now
                cv2.imshow('Hand Pose',view(frame,uv,p,name,yaw,fps,smooth,front,auto))
                key=cv2.waitKey(1)&255
                ch=chr(key).lower() if 0<=key<128 else ''
                if key==27 or ch=='q' or cv2.getWindowProperty('Hand Pose',cv2.WND_PROP_VISIBLE)<1:break
                if ch in ('a','d'):
                    auto=False
                    front=False
                    yaw+=.18 if ch=='d' else -.18
                if key==32 or ch=='r':
                    auto=not auto
                    if auto:front=False
                if ch=='f':
                    front=not front
                    if front:
                        auto=False
                        yaw=0.0
                if ch=='s':
                    smooth=not smooth
                    f2d.reset()
                    f3d.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__=='__main__':
    tuned=ROOT/'weights'/'wilor_exp_a.ckpt'
    arg=argparse.ArgumentParser()
    arg.add_argument('--source',default='0')
    arg.add_argument('--gpu',action='store_true')
    arg.add_argument('--bone-mm',type=float)
    arg.add_argument('--views',type=int,default=None)
    arg.add_argument('--ckpt',type=str,default=None)
    arg.add_argument('--no-smooth',action='store_true')
    arg.add_argument('--front',action='store_true')
    args=arg.parse_args()
    if args.bone_mm is not None and (not args.gpu or not 0<args.bone_mm<100):
        arg.error('Use --gpu and a measured middle MCP to PIP length in mm')
    ckpt=args.ckpt if args.ckpt is not None else (str(tuned) if (args.gpu and tuned.exists()) else None)
    views=args.views if args.views is not None else (1 if (args.gpu and ckpt is not None) else 5)
    run(args.source,args.gpu,args.bone_mm,views=views,ckpt=ckpt,smooth=not args.no_smooth,front=args.front)
