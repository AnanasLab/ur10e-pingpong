# Simulation only. [label, TCP ref, scaling of the pair of IK bounds, acceleration].
profiles=[
 ('stock',.08,1,3),
 ('acceleration',.08,1,6),
 ('tcp',.40,1,3),
 ('ik',.08,4,3),
 ('tcp_acc',.40,1,6),
 ('mid',.16,1.6,3),
 ('tcp_ik',.40,4,3),
 ('mid_acc',.16,1.6,6),
 ('v24',.24,2.5,6),
 ('v32',.32,3.2,6),
 ('v40',.40,4,6),
 ('v40_hi',.40,4,9),
 ('stock_again',.08,1,3)]
G=len(profiles)
def repeat(x):
    return x[:len(x)//G].repeat(G,*([1]*(x.ndim-1)))
