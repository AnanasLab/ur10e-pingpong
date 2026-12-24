from score import np,save,csv
def report(tag='nano'):
    with open(tag+'_frames.csv') as f:rows=list(csv.DictReader(f))
    out=[]
    assert len(rows)==813
    for key in ['wrist','left','right']:
        group=[r for r in rows if r['cam']==key]
        visible=[r for r in group if r['status']=='full']
        off=[r for r in group if r['status']=='out']
        diameter=[float(r['x2'])-float(r['x1']) for r in visible]
        for c in (.25,.10,.05,.01):
            hit=[r for r in visible if float(r['conf'])>=c]
            err=[float(r['err_px']) for r in hit if float(r['iou'])>=.5]
            end=[r for r in off if float(r['conf'])>=c]
            q=np.round(np.percentile(err,[50,95]),3) if err else ['','']
            z=dict(cam=key,threshold=c,total=len(group),full=len(visible),detected=len(err),wrong_box=len(hit)-len(err),
                   off=len(off),false_when_off=len(end),partial=len(group)-len(visible)-len(off),diameter_px=round(np.median(diameter),2),
                   err_px_p50=q[0],err_px_p95=q[1])
            print(*z.values())
            out.append(z)
    save(tag+'_summary.csv',out)
if __name__=='__main__':report();report('nano_crop')
