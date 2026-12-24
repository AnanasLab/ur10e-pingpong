from series import *
if __name__=="__main__":

    jobs=[(dict(method=m,kp=p,kv=v),range(j,j+8),10) for m,p,v in [('mlp',.94,.3),('pd',.55,.23),('track',.55,.23),('hybrid',.55,.23),('hybrid',.35,.16),('hybrid',.80,.32)] for j in (0,8,16,24)]
    with Pool(5) as pool,open('tune.csv','w') as file:
        file.write(header+'\n')
        for results in pool.imap(worker,jobs):
            csv.writer(file).writerows(results)
            print(results[0][2:5],[x[5] for x in results],[x[6] for x in results],flush=True)
