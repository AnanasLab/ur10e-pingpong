# Simulation only. [label, TCP ref, scaling of the pair of IK bounds, acceleration].
profiles=[
    ('stock', .08,1,3),
    ('a45',.08,1,4.5),
    ('a6',.08,1,6),
    ('a9',.08,1,9),
    ('small',.088,1.15,4.5),
    ('small6',.088,1.15,6),
    ('v09',.09,1.3,6),
    ('v09a9',.09,1.3,9),
    ('v12',.12,1.35,6),
    ('v14',.14,1.4,6),
    ('v16',.16,1.4,6),
    ('v16a9',.16,1.4,9),
    ('v20',.2,1.4,9),
    ('stock_again',.08,1,3)]
G=len(profiles)
def repeat(x):
    return x[:len(x)//G].repeat(G,*([1]*(x.ndim-1)))
