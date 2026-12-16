"""Candidate ordering and float64 geometry from the YOLO11s experiment."""
def candidate_rows(record):
    """Stable original indices, original continuous xywh, then normalization."""
    import numpy as np
    boxes=np.asarray(record['native'],dtype=np.float64).reshape(-1,6)
    indices=sorted(range(len(boxes)),key=lambda i:-boxes[i,4])
    h,w=record['geometry']['original_hw']
    result=[]
    for i in indices:
        x1,y1,x2,y2,s,c=boxes[i]
        assert c==0 and all(np.isfinite([x1,y1,x2,y2,s,c]))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Degenerate native detector candidate")
        result.append([s,1.,x1/w,y1/h,(x2-x1)/w,(y2-y1)/h])
    assert len(result)<=300
    return result,indices
