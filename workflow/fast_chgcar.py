import numpy as np

def read_chgcar_density(path):
    """Fast CHGCAR reader: returns (cell 3x3 Angstrom, density (NGX,NGY,NGZ) in e/Ang^3)."""
    with open(path) as fh:
        lines=fh.readlines()
    scale=float(lines[1].split()[0])
    cell=np.array([[float(x) for x in lines[i].split()] for i in (2,3,4)])*scale
    vol=abs(np.linalg.det(cell))
    counts=[int(x) for x in lines[6].split()]
    nat=sum(counts)
    r=7
    if lines[7].strip().lower().startswith('s'): r=8   # selective dynamics
    r+=1                     # coord mode line
    r+=nat                   # atom coords
    # skip blanks to grid line
    while lines[r].strip()=='' : r+=1
    ng=[int(x) for x in lines[r].split()]; r+=1
    n=ng[0]*ng[1]*ng[2]
    vals=[]
    while len(vals)<n:
        vals.extend(lines[r].split()); r+=1
    flat=np.array(vals[:n],dtype=np.float64)
    dens=flat.reshape(ng,order='F')/vol     # CHGCAR stores rho*vol, Fortran order
    return cell, dens
