#import libraries 

import numpy as np
#from numba_stats import norm
from scipy import stats
from scipy.stats import norm
from scipy.integrate import quad
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline
import matplotlib.pyplot as plt 
import matplotlib.mlab as mlab
import math
import seaborn as sns
from iminuit import cost, Minuit 

#define function for fitting gaussian photopeaks with fitting tool iminuit

# @njit
def threshold(x, x0, sigma, Eth):
    # return (1+stats.norm.cdf(x+Eth, x0, sigma))
    return stats.norm.cdf(x+Eth, x0, sigma)

# @njit
def shelf(x, x0, sigma):
    return (1.-norm.cdf(x, x0, sigma))

def shelf_scipy(x, x0, sigma):
    return (1.-stats.norm.cdf(x, x0, sigma))

# @njit
def exp_tail(x, x0, sigma, gamma):
    return (np.exp(gamma*(x-x0)))

# @njit
def linear_tail(x, x0, sigma, m):
    return (1+m*(x-x0))

# @njit
def gaussian(x,x0,sigma):
    return np.exp(-(x-x0)**2/(2*sigma**2))

def gauss_plus_tail_depth(x, A, BoverA, x0, sigma_gauss, gamma, CoverB, linearm, sigma_ratio, background):
    return (A*gaussian(x,x0,sigma_gauss) + A*BoverA*exp_tail(x, x0, sigma_gauss/sigma_ratio, gamma)*shelf(x,x0, sigma_gauss/sigma_ratio) + \
            A*BoverA*CoverB*linear_tail(x, x0, sigma_gauss/sigma_ratio, linearm)*shelf(x,x0, sigma_gauss/sigma_ratio) + \
            background*shelf(x,x0, sigma_gauss/sigma_ratio))

def gauss_plus_tail_pdf(x, BoverA, x0, sigma_gauss, gamma, CoverB, linearm, sigma_ratio, background, Emin = 53., Emax = 75.):
    return gauss_plus_tail_depth(x, 1., BoverA, x0, sigma_gauss, gamma, CoverB, linearm, sigma_ratio,  background)/\
    quad(gauss_plus_tail_depth, Emin, Emax, args=(1., BoverA, x0, sigma_gauss, gamma, CoverB, linearm, sigma_ratio, background))[0]

def gauss_minus_linear_tail_depth(x, A, BoverA, x0, sigma_gauss, gamma, CoverB, linearm, sigma_ratio , background):
    return (A*gaussian(x,x0,sigma_gauss) + A*BoverA*exp_tail(x, x0, sigma_gauss/sigma_ratio, gamma)*shelf(x,x0, sigma_gauss/sigma_ratio) + \
            background*shelf(x,x0, sigma_gauss/sigma_ratio))
            
def gauss_minus_linear_tail_pdf(x, BoverA, x0, sigma_gauss, gamma, CoverB, linearm, sigma_ratio, background, Emin = 640., Emax = 672.):
    return gauss_minus_linear_tail_depth(x, 1., BoverA, x0, sigma_gauss, gamma, CoverB, linearm, sigma_ratio, background)/\
                                        quad(gauss_minus_linear_tail_depth, Emin, Emax, args=(1., BoverA, x0, sigma_gauss, gamma, CoverB, linearm, sigma_ratio, background))[0]




#defines a plotting function for gaussian photopeaks
#using iminuit plotting function (operated by CERN's ROOT team), calculates an optimal fit according to a chi-squared cost function 
#returns parameters and plot of fit
#note: will not work effectively on non-gaussian distributions

#energy is in kev
#fit functions are defined above 
#title refers to the dataset name


def minuit_plot(raw_energies, min_energy, max_energy, peak_energy, fit_func_depth, fit_func_pdf, title):  
    

    #make energy cuts to make fitting more accurate
    energies=[]
    for energy in raw_energies:
        if energy < max_energy and energy > min_energy: #these cuts can be changed
            energies.append(energy)
            
        
    #define plotting axes before deciding if youre gonna do a minuit fit 
    fig, axs = plt.subplots(1, 1, figsize=(5,5 ))

    bin_num = int(max_energy - min_energy)*4


    #plot a histogram of energies 
    hist, bin_edges = np.histogram(energies, bins=bin_num)
    hist=hist/sum(hist)


    ##################### SETTING UP MINIMIZATION #######################################################################################

    #define chi squared or 'cost' function of fit to data
    c = cost.UnbinnedNLL(energies, fit_func_pdf)


    n, bins, patches = axs.hist(energies,histtype="step", bins=bin_num, color ='cornflowerblue') #no range bc we cut energies when we read them in
    peak = bins[np.where(n == n.max())][0]  #define peak

    #define expected bounds and center of peak
    spectral_line = peak_energy
    peakMin=min_energy
    peakMax=max_energy                     


    ### Set up the minimization procedure. The initialized values are from Steve's simulations
    global_gamma = 0.50
    global_CoverB = 0.13
    global_D = 0.028
    global_sigma_ratio = 0.85


    ## Minuit as a fitting function which uses a covariance matrix to calculate and minimize errors on a fit
    m = Minuit(c, BoverA=0.5, x0=peak_energy, sigma_gauss=0.8, gamma=global_gamma,background=0.,  CoverB=global_CoverB, linearm=global_D,  sigma_ratio=global_sigma_ratio,  Emin=peakMin, Emax=peakMax)
    m.limits[ "BoverA", "sigma_ratio","sigma_gauss", "gamma", "CoverB","linearm"] = (0, None)
    m.limits["x0"] = (peakMin, peakMax) 
    m.fixed["Emin", "Emax" , "background"] = True
    m.migrad()
    m.hesse() # another minuit method for calcualting errors

    #print(m.parCss)
    #print(m.errordef)
    #m.minos()

    ### Print out the FWHM of the Gaussian component calculated by minuit w errors
    print('Minuit FWHM = ', 2.355*m.values['sigma_gauss']*spectral_line/m.values['x0'], ' +/- ', 2.355*m.errors['sigma_gauss']*spectral_line/m.values['x0'])


    ################  Plotting ###############################################


    #define histogram for histogram and minuit fit 
    hist,binedges,_ = axs.hist(energies, histtype="step",bins=bin_num)
    bin_centers = np.array((binedges[:-1] + binedges[1:]) / 2)

    #define parCss from fit in terms of data
    popt = m.values[:-2]
    A = np.sum(hist)*(bin_centers[1]-bin_centers[0])/\
        quad(fit_func_depth, np.min(energies), np.max(energies), args = (1.0, *popt))[0]
    B = A*m.values['BoverA']
    C = B*m.values['CoverB']

    #define FWHM and errors
    FWHM = 2.355*m.values['sigma_gauss']*spectral_line/m.values['x0']
    FWHM_errors = 2.355*m.errors['sigma_gauss']*spectral_line/m.values['x0']

    #plot combined fit 
    axs.plot(bin_centers,fit_func_depth(bin_centers, A, *popt),color= 'red', lw=0.5)

    #plot gaussian fit on sCse plot
    axs.plot(bin_centers, A*gaussian(bin_centers, m.values['x0'], m.values['sigma_gauss']),color= 'red', ls='--', lw=0.5)

    #plot exponential tail on sCse plot
    axs.plot(bin_centers, B*exp_tail(bin_centers, m.values['x0'], m.values['sigma_gauss']/m.values['sigma_ratio'], gamma=m.values['gamma'])*shelf(bin_centers, m.values['x0'], m.values['sigma_gauss']/m.values['sigma_ratio']),color= 'red', ls='--', lw=0.5)


    #plt.plot(bin_centers, C*linear_tail(bin_centers, m.values['x0'], m.values['sigma_gauss']/m.values['sigma_ratio'], m.values['linearm'])*shelf(bin_centers, m.values['x0'], m.values['sigma_gauss']/m.values['sigma_ratio']),color= 'red', ls='--', lw=0.5)
    #plt.plot(bin_centers, C*step(bin_centers, m.values['x0'], m.values['sigma_gauss']/m.values['sigma_ratio'], m.values['linearm'])*shelf(bin_centers, m.values['x0'], m.values['sigma_gauss']/m.values['sigma_ratio']),color= 'red', ls='--', lw=0.5)
    #plot background 
    #print("C=", C)
    #print (step(bin_centers, m.values['x0'], m.values['sigma_gauss']/m.values['sigma_ratio'], m.values['linearm'])*shelf(bin_centers, m.values['x0'], m.values['sigma_gauss']/m.values['sigma_ratio']))

    axs.set_xlabel('Energy (keV)', fontsize=14.)
    axs.set_ylabel('Counts', fontsize=14.)


    #list the Minuit FWHM w errors on the plot
    axs.text(peakMin, fit_func_depth(bin_centers, A, *popt).max()*0.7, 'FWHM = ' + str(round(FWHM, 4))+ ' +/- ' + str(round(FWHM_errors, 4)) +' keV', fontsize=14.)
    axs.text(peakMin, fit_func_depth(bin_centers, A, *popt).max()*0.9, '$\mu$ = ' + str(round(m.values['x0'], 5)), fontsize=14.)
    axs.text(peakMin, fit_func_depth(bin_centers, A, *popt).max()*0.8,  "$\sigma$ = " + str(round(m.values['sigma_gauss']*spectral_line/m.values['x0'], 4)), fontsize=14.)
    axs.set_title(title, fontsize=16.)

    
    plt.show()
    return m.values['x0']
    
    







    #define spline function that:
# (1) takes a spline fit of a dataset
# (2) calculates a FWHM and FWTM from the fit
# (3) returns plots w spline fit and FWHM and FWTM listed and plotted 
# (4) returns ratio of FWHM/FWTM 


#NOTES:
#energy is in kev
#title refers to the dataset name

def spline(raw_energies, min_energy, max_energy, title, FWHMline=False):
    
    #make energy cuts to make fitting more accurate
    energies=[]
    for energy in raw_energies:
        if energy < max_energy and energy > min_energy: #these cuts can be changed
            energies.append(energy)

     #define plotting axes before deciding if youre gonna do a minuit fit 
    fig, axs = plt.subplots(1, 1, figsize=(5,5 ))
    
    bin_num = int(max_energy - min_energy)*4  
    
    #define histogram
    hist,binedges,_  = plt.hist(energies, histtype="step", bins=bin_num,weights=np.full_like(energies, 0.5), color ='cornflowerblue')

    #use axes from plotting function to plot spline fot from this function 
    
    #plt.yscale('log')
    axs.set_xlabel('Energy (keV)', fontsize=14.)
    axs.set_ylabel('Counts', fontsize=14.)
    axs.set_title("Spline Fit for " +str(title), fontsize= 16.)
           #4 bins per keV
    

    #plot a spline for the hist 
    bin_centers = np.array((binedges[:-1] + binedges[1:]) / 2)
    n, bins, patches = axs.hist(energies,histtype="step", bins=bin_num, weights=np.full_like(energies, 0.5), color ='cornflowerblue')
    spline = UnivariateSpline(bin_centers, n)
    axs.plot(bin_centers, spline (bin_centers), color = 'red',linestyle ='--', label='spline')

    #plot FWHM and FWTM as horizontal lines
    tenth_max = np.max(hist)/10
    half_max= np.max(hist)/2
    #axs.axhline(y = tenth_max, color = 'mediumorchid', linestyle = ':', label="FWTM") 
    

    
    #define FWHM and FWTM splines by subtracting a portion of the peak value from the hist values
    FWHM_spline = UnivariateSpline(binedges[:-1], hist-0.5*np.max(hist))
    FWTM_spline = UnivariateSpline(binedges[:-1], hist-0.1*np.max(hist))

    #calculate FWHM and FWTM by subtracting roots of y-shifted spline fit 
    FWHM = FWHM_spline.roots()[-1]-FWHM_spline.roots()[0]
    FWTM = FWTM_spline.roots()[-1]-FWTM_spline.roots()[0]

    if FWHMline==True:
        axs.plot([FWHM_spline.roots()[0],FWHM_spline.roots()[-1] ], [half_max, half_max], ls="--", color='black', label ="FWHM")
    else:
        axs.axhline(y = half_max, color = 'darkblue', linestyle = ':', label="FWHM") 


    #define errors 

    #integrate for total counts

    integral_spline = spline.integral(bin_centers[0], bin_centers[-1])

    #calculate error for gaussian distribution 
    gaussian_error = FWHM/np.sqrt(integral_spline*2)
    print(f"Error on FWHM: {gaussian_error:.4f}")

    #write FWHM and FWTM on plot
    axs.text(min_energy+1, np.max(hist)*0.95,  "FWHM = " + str(round(FWHM, 2)) +" keV", fontsize =16.)
    axs.text(min_energy+1, np.max(hist)*0.85,  "FWTM = " + str(round(FWTM, 2)) +" keV", fontsize =16.)
    axs.text(min_energy+1, np.max(hist)*0.75,  "FWTM/FWHM = " + str(round(FWTM/FWHM, 6)) +" keV", fontsize =16.)

    axs.legend(fontsize=12.)
    plt.show()
 #plot a spline fit of the dataset and calculate FWHM and FWTM 
    return FWHM, gaussian_error

#MULTI SPLINE
#plot photopeaks across anneals for Cs-137 by scaling by counts/s 

#energies is an list of energy lists for each dataset of DC or AC strips in keV
#min_energy is lower bound in keV
#max_energy is upper bound in keV
#change colors from defult color w color list
#exposure time list is a list of total exposure time in mins for each data set 
#label list is a list of strings for labels in the legend

def spline_adjustablebins(raw_energies, min_energy=400, max_energy=3000, title="", bins=100, FWHMline=False):
    # Filter raw energies within specified bounds
    energies = [e for e in raw_energies if min_energy <= e <= max_energy]

    fig, axs = plt.subplots(1, 1, figsize=(5,5))

    # Compute histogram
    hist, binedges, _ = axs.hist(
        energies, 
        histtype="step", 
        bins=bins, 
        range=(min_energy, max_energy), # Ensures bins span exact [min_energy, max_energy] range
        weights=np.full_like(energies, 0.5), 
        color='cornflowerblue'
    )

    bin_centers = (binedges[:-1] + binedges[1:]) / 2.0

    # Fit spline to histogram
    spline = UnivariateSpline(bin_centers, hist)
    
    # Plot spline curve over x range starting at min_energy (400 keV)
    x_dense = np.linspace(min_energy, max_energy, 1000)
    axs.plot(x_dense, spline(x_dense), color='red', linestyle='--', label='spline')

    # Calculate levels for FWHM and FWTM
    half_max = np.max(hist) / 2.0
    tenth_max = np.max(hist) / 10.0

    # Splines for roots finding (shifted by target levels)
    FWHM_spline_ssd = UnivariateSpline(bin_centers, hist - half_max, s=0)
    FWTM_spline_ssd = UnivariateSpline(bin_centers, hist - tenth_max, s=0)

    fwhm_roots = FWHM_spline_ssd.roots()
    fwtm_roots = FWTM_spline_ssd.roots()

    # Handle multiple roots caused by low-energy tailing (pick roots closest to the peak)
    peak_energy = bin_centers[np.argmax(hist)]

    if len(fwhm_roots) >= 2:
        left_fwhm = fwhm_roots[fwhm_roots < peak_energy][-1] if any(fwhm_roots < peak_energy) else fwhm_roots[0]
        right_fwhm = fwhm_roots[fwhm_roots > peak_energy][0] if any(fwhm_roots > peak_energy) else fwhm_roots[-1]
        FWHM = right_fwhm - left_fwhm
    else:
        left_fwhm, right_fwhm, FWHM = np.nan, np.nan, np.nan

    if len(fwtm_roots) >= 2:
        left_fwtm = fwtm_roots[fwtm_roots < peak_energy][-1] if any(fwtm_roots < peak_energy) else fwtm_roots[0]
        right_fwtm = fwtm_roots[fwtm_roots > peak_energy][0] if any(fwtm_roots > peak_energy) else fwtm_roots[-1]
        FWTM = right_fwtm - left_fwtm
    else:
        FWTM = np.nan

    # Set lower and upper x-axis plot limits explicitly
    axs.set_xlim(min_energy, max_energy)
    axs.set_xlabel('Energy (keV)', fontsize=14)
    axs.set_ylabel('Counts', fontsize=14)
    axs.set_title(f"Spline Fit for {title}", fontsize=16)

    # Plot FWHM markers
    if FWHMline and not np.isnan(FWHM):
        axs.plot([left_fwhm, right_fwhm], [half_max, half_max], ls="--", color='black', label="FWHM")
    else:
        axs.axhline(y=half_max, color='darkblue', linestyle=':', label="FWHM")

    # Integral calculation
    integral_spline = spline.integral(min_energy, max_energy)
    gaussian_error = FWHM / np.sqrt(integral_spline * 2) if integral_spline > 0 and not np.isnan(FWHM) else np.nan
    print(f"Error on FWHM: {gaussian_error:.4f}")

    # Plot annotation positioning relative to plot limits
    text_x = min_energy + (max_energy - min_energy) * 0.55
    axs.text(text_x, np.max(hist) * 0.95, f"FWHM = {FWHM:.2f} keV", fontsize=10)
    axs.text(text_x, np.max(hist) * 0.85, f"FWTM = {FWTM:.2f} keV", fontsize=10)
    axs.text(text_x, np.max(hist) * 0.75, f"FWTM/FWHM = {FWTM/FWHM:.4f}", fontsize=10)

    axs.legend(fontsize=10)
    plt.show()

    return FWHM, gaussian_error




def multi_spline(energies, min_energy, max_energy, min_count, max_count,  exposure_time_list, label_list, colors= ["black"]+ sns.color_palette("husl", 10),  log=False, Q_factor=False, vline=False, splineline=False): 
    
    #import libraries needed for this function
    from scipy.interpolate import UnivariateSpline
    from scipy.signal import find_peaks
    import seaborn as sns 
    

    fig, axs = plt.subplots(1, 1, figsize=(24,12))

    #define list of bins for each hist s.t there are 4 bins per keV:
    bin_num = []
    for i in energies:
        bin = int((np.max(i)-np.min(i)))*4
        bin_num.append(bin)

    #empty list for tracking Q factor among anneals
    Q_list=[]

    for i in range(len(energies)):
    
        #define histogram
        hist,binedges,_  = plt.hist(energies[i], histtype="step", bins=bin_num[i],weights=np.full_like(energies[i], 0.5/exposure_time_list[i]), color=colors[i])
    
        #plot a spline for the hist 
        bin_centers = np.array((binedges[:-1] + binedges[1:]) / 2)
        n, bins, patches = axs.hist(energies[i],histtype="step",  bins=bin_num[i], weights=np.full_like(energies[i], 0.5/exposure_time_list[i]), label =label_list[i], color=colors[i])
        spline = UnivariateSpline(bin_centers, n)
        if splineline==True:
            axs.plot(bin_centers, spline (bin_centers), color = 'red',linestyle ='--', label='spline')
        
        if Q_factor== True:
            #find Q factor:  Q = (662-second peak)/height of second peak

            #find the second peak by considering just the lower half of the hist
            condition = bin_centers < 655.0
            lowbins = bin_centers[condition]
            lowcounts = n[condition]
            
            # Find the maximum counts from this range
            second_max = np.max(lowcounts)

            #now find the location of the max counts
            second_max_index = np.where(n == second_max)[0][0]  
            second_peak = bin_centers[second_max_index]
        
            Q = (661.7 - second_peak)/second_max
            print("Q-factor for", label_list[i], Q)
            Q_list.append(Q)
        
                
        #integrate for total counts
    
        integral_spline = spline.integral(bin_centers[0], bin_centers[-1])
        #print(f"Integral (UnivariateSpline): {integral_spline:.4f}")
        #print(label_array[i])
    
    
    #for log plots if you want to 
    if log == True:
        plt.yscale('log')
    
    #label axes
    axs.set_xlabel('Energy (keV)', fontsize=26.)
    axs.set_ylabel('Counts $min^{-1}$', fontsize=26.)
    
    if vline==True:
    	plt.axvline(661.7, ls ="--", color = '#ff7f0e', lw=3) 


    axs.legend(fontsize=28.0, loc='upper left')
    plt.grid()
    axs.tick_params(labelsize=24.)
    axs.set_xlim(min_energy, max_energy)
    axs.set_ylim(min_count, max_count)
    
    plt.show()
    
    if Q_factor==True:
        return Q_list


########################################################################################################################################################################################

def errors(datasets, FWHMs):
    errors=[]
    for data, fwhm in zip(datasets, FWHMs):
        counts=len(data)
        err = fwhm/np.sqrt(8*counts)
        errors.append(err)
        
    return errors


###########################################################################################################################################################################################
# Modified mean_std function that calculates min_energy based on 5 consecutive bins with counts >= 10% of peak count
def mean_std(ax, energies, title, max_energy=665., scale_factor=1.0, RT=False):
    """
    Determines lower energy cutoff based on a threshold of peak counts, 
    calculates mean, std dev, FWHM, and uncertainty, and plots the result.
    """
    # Filter energies within the relevant initial range
    cutoff_energies = energies[(energies >= 550.) & (energies <= 662)] 
    
    # Define histogram bins
    bin_num = int((662 - 550) * 4)
    counts, bin_edges = np.histogram(cutoff_energies, bins=bin_num, range=(550, 662))
    
    # Determine peak count and threshold
    peak_count = np.max(counts) if len(counts) > 0 else 0
    threshold = 0.15 * peak_count

    # Find min_energy dynamically
    min_energy = 550
    consecutive_count = 0  
    count_num = 3  # Number of consecutive bins to confirm threshold

    for i in range(bin_num - 1, -1, -1):
        if counts[i] <= threshold:
            consecutive_count += 1
        else:
            consecutive_count = 0  
        
        if consecutive_count >= count_num:
            min_energy = bin_edges[i - count_num - 1]  
            break
    
    if RT:
        min_energy = 475
    
    # Filter energies based on determined range
    energies_filtered = energies[(energies >= min_energy) & (energies <= max_energy)]  
    
    # Compute statistics
    mean = np.mean(energies_filtered)
    std_dev = np.std(energies_filtered)
    FWHM = 2.355 * std_dev
    
    # Compute statistical uncertainty
    N = len(energies_filtered)
    if N > 1:
        FWHM_uncertainty = 2.355 * (std_dev / np.sqrt(2 * N))
    else:
        FWHM_uncertainty = np.nan  # Avoid division by zero
    
    # Plot histogram on provided axis
    bin_num_fit = int((max_energy - min_energy) * 4)
    ax.hist(energies_filtered, bins=bin_num_fit, range=(min_energy, max_energy), 
            alpha=0.6, color='g', label=f'FWHM$_{{eff}}$ = {FWHM:.2f} ± {FWHM_uncertainty:.3f} keV')
    
    # Plot vertical mean and standard deviation lines
    ax.axvline(mean, color='r', linestyle='dashed', linewidth=2.5, label=f'$\\mu$ = {mean:.2f} keV')
    ax.axvline(mean - std_dev, color='b', linestyle='dashed', linewidth=2.5, label=f'$\\sigma$ = {std_dev:.2f} keV')
    ax.axvline(mean + std_dev, color='b', linestyle='dashed', linewidth=2.5)
    
    # Set labels and formatting
    font_size = 12 * scale_factor
    ax.set_xlim(min_energy, max_energy)
    ax.set_xlabel('Energy (keV)', fontsize=font_size+2)
    ax.set_ylabel('Counts', fontsize=font_size+2)
    ax.set_title(title, fontsize=1.4 * font_size)
    ax.legend(fontsize=1.0*font_size, loc='upper left')
    ax.tick_params(labelsize=font_size)
    
    return FWHM, FWHM_uncertainty




############################################################################################################################################################################################



 #fun lil function for characterizing trapping length for AC and DC sides 
#read in the spline plotting function which calculates and outputs the FWHM

def trapping_len(preRadSpline, postRadSpline): 
    #define params 
    d = 1.5 # distance between strips for COSI detectors in cm 
    FWHM_prerad= preRadSpline[0]
    FWHM_postrad = postRadSpline[0]
    delta_FWHM = np.sqrt(FWHM_postrad**2 - FWHM_prerad**2)
    
    lambda_trap = 0.68* d /(delta_FWHM/662) #0.68 is a conversion factor derived in litterature, refer to Steve
    
    return lambda_trap


def strip_sort(energies, stripID):
    from collections import defaultdict
    mapping = defaultdict(list)
    # Populate the mapping
    for strip, e in zip(stripID, energies):
        mapping[strip].append(e)
    
    # Ensure all numbers 1-37 are included in the final result, even if they have no corresponding values
    all_strips = list(range(1, 38))
    grouped_energies = [mapping[strip] for strip in all_strips]
  
    return grouped_energies




#function which gives the spectra of individual strips and plots them
# takes in a list of energies and uses strip_sort function to sort them by strip
#energies should be energies for all events 
#stripID is list of strip IDs that are also read in for all events

def strip_spectra(energies, stripID):
    
    strip_energies=strip_sort(energies, stripID)  
    for i in range(len(strip_energies)):
        
    
        bin_num = 300#int(np.max(energies) - np.min(energies))*1 
        plt.hist(strip_energies[i], bin_num, histtype="step")

        plt.title(  "strip "+ str(i+1))
        
        #vertical lines to mark expected decays to see where strip by strip gain shifts might be
        #plt.axvline(661.7, color="purple", ls = "--")
        #plt.axvline(653, color="r", ls = "--")
        plt.xlim(500, 700)
        plt.legend()
        plt.show()




##############   functions for fitting and interpolations ##########################################

#exponential decay fititng function

 # Define the exponential decay function
def exponential_decay(product, A, l):
    return A * np.exp(-l / product) 

def exponential_decay2(t, A, tau, C):
    return A * np.exp(-t / tau) + C

def decayfit(x_data, y_data, y_err, A_init, tau_init, C_value, xmin, xmax):

    x_array = np.array(x_data)
    y_array = np.array(y_data)
    y_err_array = np.array(y_err)
    print(y_err)
    
    initial_guess = [A_init, tau_init, C_value]
    bounds = ([0, 0, 0], [np.inf, np.inf, y_data[-1]])  # Allow all parameters to vary
    
    popt, pcov = curve_fit(exponential_decay2, x_array, y_array, p0=initial_guess, sigma=y_err_array,  bounds=bounds)#,
    A_fit, tau_fit, C_fit = popt
    
    errors = np.sqrt(np.diag(pcov))  # Standard deviations of fitted parameters
    A_err, tau_err, C_err = errors
    
     
    x_continuous = np.linspace(xmin, xmax, 100)
    y_continuous = exponential_decay2(x_continuous, A_fit, tau_fit, C_fit)
    
    ################ chi sqaured calculation ############################################################
    # Generate fitted curve
    y_fit = exponential_decay2(x_array, A_fit, tau_fit, C_fit)
    # Compute residuals
    residuals = y_array - y_fit
    

    # Estimate error per data point (assuming constant error if not given)
   
    sigma = y_err_array #[x * 40 for x in y_err] #alter sigma st we get chi squared of 1 when fitting is defaulted to scale

    # Compute chi-squared
    chi_squared = np.sum((residuals / sigma) ** 2)
    reduced_chi_squared = chi_squared / (len(x_array) - len(popt))  # Reduced χ²
    
    ########################################################################################################
    
   
    print(f"Decay Constant (τ): {-tau_fit} ± {tau_err}")
    print(f"Amplitude (A): {A_fit} ± {A_err}")
    print(f"Constant (C): {C_fit} ± {C_err}")
    print(f"Chi-Squared: {chi_squared:.2f}")
    print(f"Reduced Chi-Squared: {reduced_chi_squared:.2f}")
    
    
    # Compute uncertainty bounds separately for A, C, and tau
    y_upper_tau = exponential_decay2(x_continuous, A_fit, tau_fit + tau_err, C_fit)
    y_lower_tau = exponential_decay2(x_continuous, A_fit, tau_fit - tau_err, C_fit)
    y_upper_C = exponential_decay2(x_continuous, A_fit, tau_fit, C_fit + C_err)
    y_lower_C = exponential_decay2(x_continuous, A_fit, tau_fit, C_fit - C_err)
    y_upper_A = exponential_decay2(x_continuous, A_fit + A_err, tau_fit, C_fit)
    y_lower_A = exponential_decay2(x_continuous, A_fit - A_err, tau_fit, C_fit)
    
    return x_continuous, y_continuous, tau_fit, A_fit, C_fit, y_upper_tau, y_lower_tau, y_upper_C, y_lower_C, y_upper_A, y_lower_A, tau_err, C_err

def exp_plot(x_data, y_data, y_err, A_init, tau_init, C_value, xmin, xmax, ymin, ymax, xlabel, ylabel, labels=False):
    plt.figure(figsize=(8, 6))
    
    x_fit, y_fit, tau_fit, A_fit, C_fit, y_upper_tau, y_lower_tau, y_upper_C, y_lower_C, y_upper_A, y_lower_A, tau_err, C_err = decayfit(x_data, y_data,y_err, A_init, tau_init, C_value, xmin, xmax)
    
    print(f"Decay Constant: {-tau_fit}\nAmp: {A_fit}\nConstant: {C_fit}")
    
     # Scatter plot of data points with error bars
    plt.errorbar(x_data, y_data, yerr=y_err, fmt='o', label='Data', capsize=3)
    
    plt.scatter(x_data, y_data, label="Data", color='blue')
    plt.plot(x_fit, y_fit, 'r', label='Exponential Fit')
    
    # Plot separate uncertainty bounds for A, C, and tau
    plt.fill_between(x_fit, y_lower_tau, y_upper_tau, color='blue', alpha=0.2, label='Tau Uncertainty')
    plt.fill_between(x_fit, y_lower_C, y_upper_C, color='green', alpha=0.2, label='C Uncertainty')
    plt.fill_between(x_fit, y_lower_A, y_upper_A, color='purple', alpha=0.2, label='Amplitude Uncertainty')
    
    if labels:
        # Labels for data points
        for i, label in enumerate(labels):
            if i!=len(labels)-3:
                plt.text(x_data[i] + 35, y_data[i] + 0.05, label, ha='right', fontsize=11)
            else:
                print(x_data[-3], y_data[-3] )
                plt.text(x_data[-3]-5 , y_data[-3] - 0.030, label, ha='right', fontsize=11)
   #Display chi-squared value in the plot
#     plt.text(
#         xmin + 5, ymin + (ymax - ymin) * 0.1,  
#         f"χ² = {chi_squared:.2f}\nReduced χ² = {reduced_chi_squared:.2f}", 
#         fontsize=12, bbox=dict(facecolor='white', alpha=0.5)
#     )
    
    plt.ylabel(ylabel, fontsize=12)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylim(ymin, ymax)
    plt.xlim(xmin-10, xmax)
    
    plt.grid(True)
    plt.legend()
    plt.show()



    # define a function with plots two datasets on 2 y axes and the fitted curves
def _fit_and_draw(ax, x_data, y_data, y_err, A_init, tau_init, C_value, xmin, xmax,
                  color, marker, data_label, fit_label):
    """Fit once, draw data with error bars, fit curve, and 1-sigma uncertainty band."""
    (x_fit, y_fit, tau, A, C,
     y_up_tau, y_lo_tau, y_up_C, y_lo_C, y_up_A, y_lo_A,
     tau_err, C_err) = decayfit(x_data, y_data, y_err, A_init, tau_init, C_value, xmin, xmax)

    # Envelope of the individual parameter variations -> one shaded band
    variations = np.vstack([y_up_tau, y_lo_tau, y_up_C, y_lo_C, y_up_A, y_lo_A])
    band_lo, band_hi = variations.min(axis=0), variations.max(axis=0)

    data = ax.errorbar(x_data, y_data, yerr=y_err, fmt=marker, color=color,
                       markersize=7, markeredgecolor="white", markeredgewidth=0.6,
                       ecolor=color, elinewidth=1.2, capsize=4, capthick=1.2,
                       label=data_label, zorder=3)
    line, = ax.plot(x_fit, y_fit, "-", color=color, lw=2, zorder=2,
                    label=fr"{fit_label}: $\tau = {tau:.0f} \pm {tau_err:.0f}$ h")
    band = ax.fill_between(x_fit, band_lo, band_hi, color=color, alpha=0.18,
                           lw=0, zorder=1, label=r"$\pm1\sigma$ fit uncertainty")
    return [data, line, band], (A, tau, C, tau_err, C_err)


def exp_plot_doubleaxis(x_data, xmin, xmax, xlabel,
                        y_data1, y_err1, A_init1, tau_init1, C1, ymin1, ymax1, ylabel1,
                        y_data2, y_err2, A_init2, tau_init2, C2, ymin2, ymax2, ylabel2,
                        labels=None, title=None, savepath=None):
    color1, color2 = "#1f77b4", "#d62728"   # blue (left axis), red (right axis)

    fig, ax1 = plt.subplots(figsize=(9, 6), constrained_layout=True)
    ax2 = ax1.twinx()

    print("---- Axis 1:", ylabel1)
    h1, fit1 = _fit_and_draw(ax1, x_data, y_data1, y_err1, A_init1, tau_init1, C1, xmin, xmax,
                             color1, "o", "Associated trapping products", "Fit")
    print("---- Axis 2:", ylabel2)
    h2, fit2 = _fit_and_draw(ax2, x_data, y_data2, y_err2, A_init2, tau_init2, C2, xmin, xmax,
                             color2, "*", "Experimental data", "Fit")
    h2[0][0].set_markersize(11)   # stars read smaller than circles

    # Point labels (on axis 1)
    if labels:
        for x, y, lab in zip(x_data, y_data1, labels):
            ax1.annotate(lab, (x, y), xytext=(6, 6), textcoords="offset points",
                         fontsize=10, color=color1)

    # Axes, limits, colour-coded labels/ticks
    pad = 0.03 * (xmax - xmin)          # keep edge points from being clipped
    ax1.set_xlim(xmin - pad, xmax + pad)
    ax1.set_xlabel(xlabel, fontsize=13)
    ax1.set_ylim(ymin1, ymax1)
    ax2.set_ylim(ymin2, ymax2)
    for ax, col, lab in [(ax1, color1, ylabel1), (ax2, color2, ylabel2)]:
        ax.set_ylabel(lab, fontsize=14, color=col)
        ax.tick_params(axis="y", colors=col, labelsize=11)
        ax.tick_params(axis="x", labelsize=11)
    ax2.spines["left"].set_color(color1)
    ax2.spines["right"].set_color(color2)
    ax1.grid(True, ls="--", alpha=0.4)

    # Left axis on top so its points/labels aren't hidden by the right axis
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    # Single combined legend
    handles = h1 + h2
    ax1.legend(handles, [h.get_label() for h in handles], loc="upper right",
               fontsize=10, framealpha=0.9, ncol=2)

    if title:
        ax1.set_title(title, fontsize=14)
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")
    plt.show()
    return fig, (ax1, ax2), fit1, fit2

###################################################################################################################################################################################

# Double exponential function with tau1 fixed
def double_exp_fixed_tau1(t, A1, A2, tau2, C=3):
    tau1 = 375.0  # Fix tau1 to a known value (e.g., 1.0)
    return A1 * np.exp(-t / tau1) + A2 * np.exp(-t / tau2) + C

# Function to fit double exponential with fixed tau1 and plot the result
def fit_double_exponential_fixed_tau1(t_data, y_data, initial_guess, C=3):
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.optimize import curve_fit

    bounds=([0, 70, 0], [38, 115, 75])
    # Fit the data using curve_fit, where only A1, A2, and tau2 are fitted
    popt, pcov = curve_fit(double_exp_fixed_tau1, t_data, y_data, p0=initial_guess, bounds=bounds)
    
    # Extract the optimal parameters
    A1_fit, A2_fit, tau2_fit = popt
    tau1_fixed = 375.0  # Fixed tau1 value
    print(f"Fitted Parameters: A1 = {A1_fit}, A2 = {A2_fit}, tau2 = {tau2_fit}, tau1 (fixed) = {tau1_fixed}")
    
     # Calculate the standard deviations (errors) on the parameters
    perr = np.sqrt(np.diag(pcov))  # Standard deviations (errors)
    
    print("errors:" + str(np.sqrt(np.diag(pcov))))
    print(pcov)
    
#     print(f"Parameter Errors:")
#     print(f"Error on A1 = {perr[0]}")
#     print(f"Error on A2 = {perr[1]}")
#     print(f"Error on tau2 = {perr[2]}")
    
    # Generate fitted data for the whole curve
    t_fit = np.linspace(min(t_data), max(t_data), 1000)
    y_fit = double_exp_fixed_tau1(t_fit, *popt)
    
    # Generate the individual exponential components
    exp1 = A1_fit * np.exp(-t_fit / tau1_fixed)+ C  # First exponential component
    exp2 = A2_fit * np.exp(-t_fit / tau2_fit) + C  # Second exponential component
    
    # Plot the data, the fitted curve, and the individual exponentials
    plt.figure(figsize=(8, 6))
    
    # Plot the original data points
    plt.scatter(t_data, y_data, color='red', label='Data points')
    
    # Plot the full fitted curve
    plt.plot(t_fit, y_fit, label=f'Fitted curve', color='blue', linewidth=2)
    
    # Plot the individual exponential components
    plt.plot(t_fit, exp1, '--', label=f'Component 1: A1 * exp(-t/tau1)', color='green')
    plt.plot(t_fit, exp2, '--', label=f'Component 2: A2 * exp(-t/tau2)', color='orange')
    
    # Labels and legend
    plt.xlabel('Time (t)')
    plt.ylabel('Value (y)')
    plt.legend()
    plt.title('Double Exponential Fit with Individual Components')
    plt.grid(True)
    plt.show()

    return popt

    # Objective function for lmfit
def objective(params, t, data):
    A1 = params['A1']
    A2 = params['A2']
    tau2 = params['tau2']
    model = double_exp_fixed_tau1(t, A1, A2, tau2)
    return model - data

# Fit function using lmfit
def fit_with_lmfit(t_data, y_data, initial_guess, lambda_reg=0.1):
    import lmfit
    # Create a model object
    params = lmfit.Parameters()
    
     # Set bounds for A1 (0 <= A1 <= 38), A2 and tau2 with no bounds
    params.add('A1', value=initial_guess[0], min=0, max=38)  # Upper bound for A1
    params.add('A2', value=initial_guess[1], min=0)  # No bounds for A2
    params.add('tau2', value=initial_guess[2], min=0)  # No bounds for tau2


    # Create a Model object
    model = lmfit.Model(double_exp_fixed_tau1, independent_vars=['t'])
    model.set_param_hint('tau1', value=375.0, vary=False)  # Fix tau1

    # Perform the fit
    result = model.fit(y_data, params, t=t_data)
    print(result.fit_report())
    return result

#trying to figure out how to calculate effective FWHM 
def eff_FWHM(energies, min_energy, max_energy, title):
    
    bin_num = int(max_energy - min_energy)*4
    print(bin_num)
    hist, bins = np.histogram(energies, bins=bin_num, range=(min_energy, max_energy), density=True)

    # Step 2: Compute the cumulative distribution function (CDF)
    cdf = np.cumsum(hist * np.diff(bins))  # Cumulative sum, multiplying by bin widths

    # Step 3: Find the two points corresponding to the 12% and 88% cumulative probability
    lower_bound = np.searchsorted(cdf, 0.12)  # First point where CDF reaches 12%
    upper_bound = np.searchsorted(cdf, 0.88)  # First point where CDF reaches 88%

    # Step 4: The actual points on the histogram corresponding to the two bounds
    left_point = bins[lower_bound]
    right_point = bins[upper_bound]

    # Step 5: Calculate the distance between the pointsd
    eff_FWHM = right_point - left_point

    # Output the result
    print(f"Left point: {left_point}")
    print(f"Right point: {right_point}")
    print(f"Distance between points: {eff_FWHM}")

    # Optionally, plot the histogram and the identified points
    plt.hist(energies, bins=bin_num,range=(min_energy, max_energy),  alpha=0.6, color='g', label=f'Effective FWHM: {eff_FWHM:.2f} keV')
    plt.axvline(left_point, color='r', linestyle='dashed', label=f'Left point: {left_point:.2f}')
    plt.axvline(right_point, color='b', linestyle='dashed', label=f'Right point: {right_point:.2f}')
    plt.xlim(min_energy, max_energy)
    plt.title(title)
    #plt.ylim(max_energy)
    plt.legend()
    plt.savefig(f'Eff_FWHM/{title}')
    plt.show()
    
    return eff_FWHM


    ################################################### plotting functions I was using for unoised simulated data ##############################################################

    #add the gaussian noise expected from the COSI detector response (sans trapping)
#
def add_noise(data_ac, data_dc, noise_ac, noise_dc): #data is an array of datasets, noise is FWHM in keV


    std_dc = noise_dc/2.335
    std_ac = noise_ac/2.335
    
    #empty lists to store noisy data
    dc_noised =[]
    ac_noised=[]
    
    for i in range(len(data_dc)):
        
        bin_num_dc = len(data_dc[i])
        bin_num_ac = len(data_ac[i])
        
        noise_dc = np.random.normal(loc=661.657, scale=std_dc, size=bin_num_dc)
        noise_ac = np.random.normal(loc=661.657, scale=std_ac, size=bin_num_ac)
    
        #add noise to data 
        dc_noised.append(data_dc[i]+noise_dc)
        ac_noised.append(data_ac[i]+noise_ac)

    return ac_noised, dc_noised, noise_ac, noise_dc





    ####################################################################
    #plot raw data, noise, and noised data 
#steve later produced data that was already noised, making this function useless

def plot_noised_data(data_ac, data_dc, noise_ac, noise_dc):

    ac_noised = add_noise(data_ac, data_dc, noise_ac, noise_dc)[0]
    dc_noised = add_noise(data_ac, data_dc, noise_ac, noise_dc)[1]
    noise_ac = add_noise(data_ac, data_dc, noise_ac, noise_dc)[2]
    noise_dc = add_noise(data_ac, data_dc, noise_ac, noise_dc)[3]
    

    for i in range(len(data_dc)):
        
        #dc
        plt.hist(dc_noised[i]- 661.657, bins=150, label="noised data")
        plt.hist(data_dc[i], bins=150,  histtype="step",label ="raw data")
        plt.hist(noise_dc, bins=150, histtype="step",label ="noise")
        plt.xlim(650, 665)
        plt.title("DC strips: $[n \sigma]^{-1} = $"+ str(product_val[i]))
        plt.legend()
        plt.show()
        
        #ac
        plt.hist(ac_noised[i]- 661.657, bins=150, label="noised data")
        plt.hist(data_ac[i], bins=150, histtype="step", label ="raw data")
        plt.hist(noise_ac, bins=150, histtype="step",label ="noise")
        plt.xlim(655, 665)
        plt.title("AC strips: $[n \sigma]^{-1} = $"+ str(product_val[i]))
        plt.legend()
        plt.show()
      


########################################### FWHM to noh interpolation function for simulation data ########################################################


from scipy.interpolate import interp1d

def create_fwhm_to_noh_function(noh_array, fwhm_array, kind='linear'):
    """
    Creates an inverse lookup function that accepts a FWHM value 
    and returns the corresponding 'noh' value based on your simulation data.
    
    Parameters:
    -----------
    noh_array  : array-like -> Array of noh values [10, 14, 20, ..., 2000]
    fwhm_array : array-like -> Corresponding measured FWHM values (keV)
    kind       : str        -> Interpolation type ('linear', 'cubic', 'quadratic')
    
    Returns:
    --------
    fwhm_to_noh : function  -> A callable function: noh = fwhm_to_noh(target_fwhm)
    """
    # 1. Sort inputs by FWHM in ascending order (required by interp1d)
    # Since FWHM decreases as noh increases, sorting by FWHM flips the arrays
    sorted_indices = np.argsort(fwhm_array)
    fwhm_sorted = np.array(fwhm_array)[sorted_indices]
    noh_sorted = np.array(noh_array)[sorted_indices]
    
    # 2. Build 1D Inverse Interpolator
    # bounds_error=False + fill_value="extrapolate" allows evaluation near edge limits
    interpolator = interp1d(
        fwhm_sorted, 
        noh_sorted, 
        kind=kind, 
        bounds_error=False, 
        fill_value="extrapolate"
    )
    
    # 3. Wrapper function with sanity checks and boundary clipping
    def fwhm_to_noh(target_fwhm):
        target_fwhm = np.asarray(target_fwhm)
        
        # Issue warnings if target FWHM is outside simulation bounds
        min_fwhm, max_fwhm = fwhm_sorted[0], fwhm_sorted[-1]
        if np.any(target_fwhm < min_fwhm) or np.any(target_fwhm > max_fwhm):
            print(f"Warning: Target FWHM ({target_fwhm}) is outside training bounds [{min_fwhm:.2f}, {max_fwhm:.2f}] keV. Extrapolating.")
            
        result = interpolator(target_fwhm)
        
        # Ensure noh cannot be negative
        return np.maximum(result, 0.0)

    return fwhm_to_noh


def get_noh_with_uncertainty(target_fwhm, fwhm_err, noh_array, fwhm_array):
    """
    Returns both estimated noh and propagated uncertainty sigma_noh.
    """
    fwhm_func = create_fwhm_to_noh_function(noh_array, fwhm_array, kind='linear')
    
    # Estimate slope d(noh)/d(FWHM) numerically via central difference
    eps = 1e-4
    noh_val = fwhm_func(target_fwhm)
    d_noh_d_fwhm = (fwhm_func(target_fwhm + eps) - fwhm_func(target_fwhm - eps)) / (2 * eps)
    
    # Propagate error
    noh_err = np.abs(d_noh_d_fwhm) * fwhm_err
    return noh_val, noh_err
