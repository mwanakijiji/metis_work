## Functions for LSS analysis

# By Danny Gasman (MPIA)
# Date created: 27/11/2025

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

def make_hist(data):
    flat_array = (data).flatten()
    
    mean = np.nanmean(flat_array)  
    std = np.nanstd(flat_array)
    snr = mean / std

    return flat_array,mean,std,snr

def hist_per_wvl(data,slitMap):
    ## Assumes wavelength bin per row
    flat_array = {}
    mean = np.full(len(data[:,0]),np.nan)
    std = np.full(len(data[:,0]),np.nan)
    snr = np.full(len(data[:,0]),np.nan)

    for i in range(len(data[:,0])):
        flat_array[i],mean[i],std[i],snr[i] = make_hist(data[i,slitMap[i,:]])

    return flat_array,mean,std,snr

def make_slit_mask(data,percent,band='LM',plot=False):
    ## pixels that sample slit based on flat lamp data set

    # Set different minimum depending on band (larger dark measurement in N band)
    if band == 'LM':
        minim = 10
    elif band == 'N':
        minim = 1e4
    else:
        print('Only LM and N are valid options!!')
        return
    
    slitMask = np.zeros(np.shape(data))
    
    for i in range(len(data[:,0])):
        smoothed = gaussian_filter1d(data[i,:],3)

        if len(np.where(smoothed > minim)[0][:]):
            slitMask[i,np.where(data[i,:] > (np.nanmax(smoothed) * percent/100))[0][:]] = 1

    if plot:
        plt.figure()
        plt.imshow(slitMask,vmin=0,vmax=1)
    
    slitMask = slitMask == 1

    return slitMask