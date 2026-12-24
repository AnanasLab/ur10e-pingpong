"""Wait for separation before sampling launch velocity. Reward and evaluation only."""
def touching(b):
    geom=b.d.contact.geom
    i,j=b.contact_pair
    return bool((((geom[:,0]==i)&(geom[:,1]==j))|((geom[:,0]==j)&(geom[:,1]==i))).any())
