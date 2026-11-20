## IMPORTS ##
import numpy as np
import scipy as sp

## PARAMETER DEFINITIONS ##


# FUNCTIONS #
def rect_aurora(t, duration, width, thickness, midpoint):
    midpoint < len(t)
    return

## ROTATIONS ##
###  CARTESIAN TO CYLINDRICAL  ###
def cart2cyl(vec_cart, r0, phi0):
    rot_matrix = np.array([[np.cos(phi0), -np.sin(phi0), 0],
                            [np.sin(phi0), np.cos(phi0), 0],
                            [0, 0, 1]])
    vec_cyl = np.matmul(rot_matrix, vec_cart)
    return vec_cyl

###  CYLINDRICAL TO CARTESIAN  ###
def cyl2cart(vec_cyl, r0, phi0):
    rot_matrix = np.array([[np.cos(phi0), np.sin(phi0), 0],
                            [-np.sin(phi0), np.cos(phi0), 0],
                            [0, 0, 1]])
    vec_cart = np.matmul(rot_matrix, vec_cyl)
    return vec_cart