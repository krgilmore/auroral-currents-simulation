# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 09:54:10 2026

@author: Kendra G
"""
# PACKAGES #
import numpy as np
import scipy as sp
import geomag_model.biot_savart as bsav
from geomag_model.currents import j_birkeland, j_hall, j_pedersen
from geomag_model.geometry import cart2cyl, cyl2cart, station_position

# PARAMETERS #
dpts = 1440
mlt = np.linspace(0, 2*np.pi, dpts)

dur = [0., 0.25, 0.5, 0.75, 1.] ## % spent in auroral oval
j0 = [0., 10., 20.] ## 0-case, test1, double test1
height = [0., 1.] ## vertical distance to current system

# %% FUNCTIONS #
def r_distance(x0_pos, h0, j_pos, x_path):
    r_dist = np.stack([(x_path-x0_pos)*j_pos, ## x-comp
                       np.zeros_like(x_path),  ## y-comp
                       h0*np.ones_like(x_path)]) ## z-comp
    return r_dist

# %% # CURRENT SET UP TEST ##
for cdur in dur:
    print(f'Duration:{cdur}')
    for jcur in j0:
        print(f'Current j0:{jcur}')
        jh = j_hall(mlt, jcur, "auroral", int(0.5*dpts), int(cdur*dpts))
        jp = j_pedersen(mlt, jcur, "auroral", int(0.5*dpts), int(cdur*dpts))

        print(f'SUM j_h: {np.sum(jh)} & SUM j_p: {np.sum(jp)}')

# %% DEFINITIONS OF CURRENTS -- FOCUS ON HALL CURRENT
sel_dur = dur[2]
## TEST 0 -- CURRENT = 0 ##
jh0 = j_hall(mlt, j0[0], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jp0 = np.zeros_like(jh0) # j_pedersen(mlt, j0[0], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jb0 = np.zeros_like(jh0) # j_birkeland(mlt, j0[0], "polar", int(0.5*dpts), int(sel_dur*dpts))

j_full0 = np.stack([jh0, jp0, jb0])

## TEST 1  -- CURRENT = J1 ##
jh1 = j_hall(mlt, j0[1], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jp1 = np.zeros_like(jh1) # j_pedersen(mlt, j0[1], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jb1 = np.zeros_like(jh1) # j_birkeland(mlt, j0[1], "polar", int(0.5*dpts), int(sel_dur*dpts))

j_full1 = np.stack([jh1, jp1, jb1])

## TEST 2 -- CURRENT = 2*J1 ##
jh2 = j_hall(mlt, j0[2], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jp2 = np.zeros_like(jh2) # j_pedersen(mlt, j0[2], "auroral", int(0.5*dpts), int(sel_dur*dpts))
jb2 = np.zeros_like(jh2) # j_birkeland(mlt, j0[2], "polar", int(0.5*dpts), int(sel_dur*dpts))

j_full2 = np.stack([jh2, jp2, jb2])

# %%# DEFINITION OF R AND CALCUALTION OF DELTA B WITH DIFFERENT CURRENT STRENGTHS
db0, db1, db2 = np.zeros_like(j_full0), np.zeros_like(j_full2), np.zeros_like(j_full2)

for i_pos, c_pos in enumerate(mlt):
    r_pos = r_distance(c_pos, height[1], np.array(jh0, dtype=bool), mlt)

    db0[:, i_pos] = np.nansum(bsav.biot_savart(j_full0, r_pos, 0, 0, 0), axis=1) ## TEST 0
    db1[:, i_pos] = np.nansum(bsav.biot_savart(j_full1, r_pos, 0, 0, 0), axis=1) ## TEST 1
    db2[:, i_pos] = np.nansum(bsav.biot_savart(j_full2, r_pos, 0, 0, 0), axis=1) ## TEST 2
    # deltaB0 = biot_savart(j_full0, r_pos, 0, 0, 0) ## TEST 0
    # deltaB1 = biot_savart(j_full1, r_pos, 0, 0, 0) ## TEST 1 
    # deltaB2 = biot_savart(j_full2, r_pos, 0, 0, 0) ## TEST 2
    
# %% CALCULATE GENERATE B FROM A CLOSED RING CURRENT --> ALL IN ONE DIRECTION
# Ring current is displaced by h in the z direction and no shift in x or y direction, the view point is at the origin
r_ring = 1 ## radius of ring current
h_ring = 1 ## height shift of current

# current description in cylindrical coordinates
j_ring_cyl = np.array([np.zeros_like(mlt),  ## r-direction
                           np.ones_like(mlt),    ## phi-direction
                           np.zeros_like(mlt)]) ## z-direction

# r pointing vector i.e. between dj and viewer at (0,0,0) in cylindrical coordinates
r_ring_cyl = np.array([r_ring*np.ones_like(mlt),   ## r-direction
                               np.zeros_like(mlt),          ## phi-direction
                               h_ring*np.ones_like(mlt)])  ## z-direction

## change j and r descriptions into cartesian from cylindrical
j_ring = np.zeros_like(j_ring_cyl)
r_pos_ring = np.zeros_like(r_ring_cyl)
for i_phi0, c_phi0 in enumerate(mlt):
    j_ring[:, i_phi0] = cyl2cart(j_ring_cyl[:, i_phi0], r_ring, c_phi0, vec_dim=0)
    r_pos_ring[:, i_phi0] = cyl2cart(r_ring_cyl[:, i_phi0], r_ring, c_phi0, vec_dim=0)

# Expected and calculated B from ring current
B_ring = np.nansum(bsav.biot_savart(j_ring, r_pos_ring, 0, 0, 0), axis=1)
B_exp = [0, 0, (sp.constants.mu_0*1*r_ring**2)/(2*(h_ring**2+r_ring**2)**(3/2))]

print(f'Expected and calculated B for a ring current with R:{r_ring}, h: {h_ring}, and j0: 1')
print(f'both versions conclude the same: {B_ring == B_exp}')

# %% testing out newest modified function -- finite width disk with Hall and Pedersen currents
Idl, source = bsav.ring_elements_jP_jH(10., 15., 10., 1., 1., 0.01, 128, 128)

obs = np.array([0.0, 0.0, 1.])[:, None]
B_finring = bsav.biot_savart(Idl, obs - source).sum(axis=1)

# %% test results from rotating station
phi_15min = np.linspace(0, 2 * np.pi, 92)
phi_shift = 0.0
R_st = 1.5
delR = 0.5
pos_station = station_position(R_st, phi_15min, delR, phi_shift)