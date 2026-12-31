import numpy as np
import distance_metrics
import random
import math
import itertools

def get_it(y_train, y_train_pred,y_test_pred, num_classes):
    cm = np.zeros((num_classes, num_classes))  
    for i in range(len(y_train)):
        cm[y_train_pred[i]][y_train[i]] += 1   

    norm_cm = cm.T/((np.sum(cm,axis=1))+1e-8).T
    return norm_cm



    
def get_coeficient_matrix(y_train, y_train_pred, num_classes):
    cm = np.zeros((num_classes, num_classes))  # intiate coeficient matrix
    for i in range(len(y_train)):
        cm[y_train_pred[i]][y_train[i]] += 1   # increment the matrix (pred, actual)
    
    # norm_cm = cm.T/((np.sum(cm,axis=1)).reshape(-1, 1)+1e-8).T                   # normalize confution matrix
    norm_cm = cm.T/((np.sum(cm,axis=1))+1e-8)
    return norm_cm.T

def basic_solution(norm_cm, pred_count):
    cm = norm_cm.T*pred_count
    return cm.T

def get_init_solution(norm_cm, y_test_pred, num_classes):

    #make sure no empty row or column in norm_cm
    cm_dummy = norm_cm.copy()
    for i,r in enumerate(cm_dummy):
        if np.sum(r) == 0:
            cm_dummy[i][i] = 1

    pred_count = np.zeros(num_classes)    # intiate predicted class distribution
    for i in range(len(y_test_pred)):
        pred_count[y_test_pred[i]] += 1   # populate predicted class distribution
    
    pred_prevalence = pred_count/np.sum(pred_count)

    bs = basic_solution(norm_cm, pred_count)

    if np.linalg.det(cm_dummy) != 0:
        init_sol = np.linalg.inv(cm_dummy) @ pred_prevalence       # inverse coeficient matrix
    else:
        init_sol = np.linalg.pinv(cm_dummy) @  pred_prevalence      # pseudo inverse coeficient matrix

    init_sol = np.nan_to_num(init_sol, nan=0.0, posinf=np.sum(pred_count)/2, neginf=-np.sum(pred_count)/2)

    # init_count = np.round(init_sol*np.sum(pred_count)).astype(int)
    init_count = np.sum(bs, axis=0).astype(int)
    init_count = negative_adjustment(pred_count,init_count, num_classes)
    init_estimate = np.array(np.round(cm_dummy.T*init_count).astype(int)).T
    ini = np.sum(init_estimate, axis=1)
    rem_vec = init_count - ini
    init_estimate = total_adjustment(rem_vec, init_estimate, num_classes)

    init_count_pred = np.sum(bs, axis=1).astype(int)
    init_count_pred = negative_adjustment(pred_count,init_count_pred, num_classes)
    init_estimate_pred = np.array(np.round(cm_dummy.T*init_count_pred).astype(int)).T
    ini = np.sum(init_estimate_pred, axis=1)
    rem_vec = init_count_pred - ini
    init_estimate_pred = total_adjustment(rem_vec, init_estimate_pred, num_classes)

    return init_estimate, init_estimate_pred

def total_adjustment(rem_vec, init_estimate, num_classes):
    # print('total adjustment started ...')
    for i,k  in enumerate(rem_vec):
        if k>0:
            l = np.argmax(init_estimate[i])
            init_estimate[i][l] += k
        elif k<0:
            l = np.argmax(init_estimate[i])
            if init_estimate[i][l]>(-k):
                init_estimate[i][l] += k
            else:
                counter = 0
                rem = k
                while(rem<0):
                    if(init_estimate[i][counter]>0):
                        init_estimate[i][counter] -= 1
                        rem += 1
                    counter = (counter+1)%num_classes

    return init_estimate

def negative_adjustment(pred_count,init_count, num_classes):
    p_sum = np.sum(init_count[init_count>=0])
    n_sum = np.sum(init_count[init_count<0])

    if p_sum>2*(np.sum(pred_count)):
        init_count = pred_count

    elif n_sum>2*(np.sum(pred_count)):
        init_count = pred_count
    
    elif n_sum<2*(-np.sum(pred_count)):
        init_count = pred_count

    else:
        # print('correction process started ...', n_sum, ' ',p_sum)
        last_index = 0
        if n_sum<0:
            for i,x in enumerate(init_count):
                if x>0:
                    init_count[i] = round(x*n_sum/p_sum) + init_count[i]
                    last_index = i
                else:
                    init_count[i] = 0
            
        remaining = np.sum(pred_count) - np.sum(init_count)

        if (remaining>0 or init_count[last_index]>(-remaining)):
            init_count[last_index] = init_count[last_index] + remaining
        else:
            counter = 0
            while(remaining<0):
                if(init_count[counter]>0):
                    init_count[counter] -= 1
                    remaining += 1
                counter = (counter+1)%num_classes

    return init_count

def prob_examination(prob_train, num_classes):
    issues = 0
    for p in prob_train:
        if p<1/num_classes:
            issues += 1
        elif p<1/num_classes:
            issues += 1
    return issues

def getAccuracy(y_act,y_pred):
    correct = 0
    for i in range(len(y_act)):
        if y_act[i] == y_pred[i]:
            correct += 1

    return correct*100/len(y_act)

def get_train_distributions(y_train, y_train_pred, probs_train, num_classes,n_bins=100):
    # 1. create 2D dictionary x 2 (for probs and for histograms)
    # 2. add probabilities to each combination (pred,actual)
    # 3. make histograms for each combinations
    # 4. store histograms in dictionary for histograms
    # 5. return the histogram distionary
    prob_dictionary = {r: {c: [] for c in range(num_classes)} for r in range(num_classes)}
    hist_dictionary = {r: {c: [] for c in range(num_classes)} for r in range(num_classes)}

    for i in range(len(y_train)):
        prob_dictionary[y_train[i]][y_train_pred[i]].append(probs_train[i])

    for p in range(num_classes):
        for a in range(num_classes):
            hist, bin_edges = np.histogram(np.array(prob_dictionary[p][a]), bins=n_bins, range=(0, 1), density=False)
            hist_dictionary[p][a] = hist / (hist.sum() + 1e-8)

    return hist_dictionary, prob_dictionary


def get_test_distributions(y_test_pred, probs_test, num_classes,n_bins=100):
    # 1. create 1D dictionary x 2 (for probs and for histograms)
    # 2. add probabilities to each combination (pred,actual)
    # 3. make histograms for each combinations
    # 4. store histograms in dictionary for histograms
    # 5. return the histogram distionary
    prob_dictionary = {r: [] for r in range(num_classes)}
    hist_dictionary = {r: [] for r in range(num_classes)}

    for i in range(len(y_test_pred)):
        prob_dictionary[y_test_pred[i]].append(probs_test[i])
    
    for p in range(num_classes):
        hist, bin_edges = np.histogram(np.array(prob_dictionary[p]), bins=n_bins, range=(0, 1), density=False)
        hist_dictionary[p] = hist / (hist.sum() + 1e-8)
    
    return hist_dictionary, prob_dictionary

def get_steps(num_classes, current_combination=[]):
    # generate total neighborhood adjustments
    arr = [-1,0,1]
    if num_classes == 0:
        if sum(current_combination) == 0:
            yield tuple(current_combination)
        return
    
    for element in arr:
        new_combination = current_combination + [element]
        yield from get_steps(num_classes-1, new_combination)

def get_additional_neighbors(num_classes, step=2):
    directions = []
    index_pairs = list(itertools.combinations(range(num_classes), 2))
    
    for i, j in index_pairs:
        for sign in [-1, 1]:
            vec = [0] * num_classes
            vec[i] = -step * sign
            vec[j] = step * sign
            directions.append(tuple(vec))
    return np.array(directions)

def get_distance(estimated_hist, predicted_hist, dm):
    normalized_eh = estimated_hist/ (estimated_hist.sum() + 1e-8)
    normalized_ph = predicted_hist/ (predicted_hist.sum() + 1e-8)

    if (dm=='SE'):
        distance = distance_metrics.SE(normalized_eh, normalized_ph)
    elif(dm=='MH'):
        distance = distance_metrics.MH(normalized_eh, normalized_ph)
    elif(dm=='PS'):
        distance = distance_metrics.PS(normalized_eh, normalized_ph)
    elif(dm=='TS'):
        distance = distance_metrics.TS(normalized_eh, normalized_ph)
    elif(dm=='JD'):
        distance = distance_metrics.JD(normalized_eh, normalized_ph)
    elif(dm=='TN'):
        distance = distance_metrics.TN(normalized_eh, normalized_ph)
    elif(dm=='DC'):
        distance = distance_metrics.DC(normalized_eh, normalized_ph)
    elif(dm=='JC'):
        distance = distance_metrics.JC(normalized_eh, normalized_ph)
    elif(dm=='CB'):
        distance = distance_metrics.CB(normalized_eh, normalized_ph)
    elif(dm=='IP'):
        distance = distance_metrics.IP(normalized_eh, normalized_ph)
    elif(dm=='HB'):
        distance = distance_metrics.HB(normalized_eh, normalized_ph)
    elif(dm=='CS'):
        distance = distance_metrics.CS(normalized_eh, normalized_ph)
    elif(dm=='HM'):
        distance = distance_metrics.HM(normalized_eh, normalized_ph)
    else:
        distance = distance_metrics.HD(normalized_eh, normalized_ph)

    return distance


def pred_conditional_hists(train_hist_dictionary, p, num_classes):
    """Histograms of training samples PREDICTED as p, one per actual class a.

    get_train_distributions stores hist_dictionary[actual][pred], so the
    components for predicted class p are hist_dictionary[a][p].
    """
    return {a: train_hist_dictionary[a][p] for a in range(num_classes)}


def make_distributions(train_hist_dict, init_estimate, num_classes):
    """Weighted mixture of the class-conditional histograms {a: hist}.

    Previously the loop overwrote est_hist each iteration, so only the last
    class was used and the result did not depend on init_estimate.
    """
    weights = np.clip(np.asarray(init_estimate, dtype=float), 0, None)
    weights = weights / (weights.sum() + 1e-8)
    est_hist = np.zeros_like(np.asarray(train_hist_dict[0], dtype=float))
    for a in range(num_classes):
        est_hist += weights[a] * train_hist_dict[a]
    return est_hist / (est_hist.sum() + 1e-8)
    

def get_estimation(train_hist_dictionary, test_hist_dictionary, num_classes, neighborhood_steps, initial_estimate, dm):
    
    final_estimation = []
    total_distance = 0
    for p in range(num_classes):
        # print('correcting class ',p)
        pred_hist = test_hist_dictionary[p]
        comp_hists = pred_conditional_hists(train_hist_dictionary, p, num_classes)
        init_est_hist = make_distributions(comp_hists, initial_estimate[p], num_classes)
        init_distance = get_distance(init_est_hist, pred_hist, dm)

        min_distance = init_distance
        best_estimation = initial_estimate[p]
        # print('estimating ', p)

        # global_best_estimation = best_estimation.copy()
        # global_min_distance = min_distance
        # print('initial solution: ', best_estimation, ' distance: ', init_distance)

        while True:
            neighborhood = neighborhood_steps + best_estimation
            
            
            for current_neighbor in neighborhood:
                # print('current neighbor: ',current_neighbor)
                if not np.all(current_neighbor>= 0): continue

                est_hist = make_distributions(comp_hists, current_neighbor, num_classes)
                distance = get_distance(est_hist, pred_hist, dm)
                

                # delta = distance - min_distance

                # Accept if better or with small probability if worse
                # if delta < 0 or random.random() < math.exp(-delta / T):
                #     print('current solution: ', current_neighbor, ' distance: ', distance)
                #     min_distance = distance
                #     best_estimation = current_neighbor
                #     improvement_found = True
                    
                #     # Update global best if this is the best so far
                #     if min_distance < global_min_distance:
                #         global_best_estimation = current_neighbor.copy()
                #         global_min_distance = min_distance
                # print('current solution: ', current_neighbor, ' distance: ', distance)
                if (distance < min_distance):
                    # print('best current solution: ', current_neighbor, ' distance: ', distance)
                    min_distance = distance
                    best_estimation = current_neighbor
        
            # T *= cooling_rate  # cool down

            # if not improvement_found:
            #     break
            if min_distance < init_distance:
                init_distance = min_distance
            else: break
        
        final_estimation.append(best_estimation)
        total_distance += min_distance

    return final_estimation, total_distance

def get_actual_count(test_labels, num_classes):
    act = np.zeros(num_classes)
    for i in test_labels:
        act[i] += 1
    
    return act

def AE(act, est, num_classes):
    return np.sum(np.absolute(np.array(act)-np.array(est)))/(np.sum(act)*num_classes)


# def KLD(act, est, num_classes):
#     kld = 0
#     for i in range(num_classes):
#         if act[i]==0:
#             kld = 0
#         elif est[i]==0:
#             log_p = np.log(act[i]/1e-3)
#             kld += act[i]*log_p/np.sum(act)
#         else:
#             log_p = np.log(act[i]/est[i])
#             kld += act[i]*log_p/np.sum(act)
    
#     return kld

# def NKLD(act, est, num_classes):
#     kld = KLD(act, est, num_classes)
#     return 2*((np.exp(kld))/(1+ np.exp(kld))) - 1
     


def KLD(act, est, num_classes, eps=None):
    """KL(p_true || p_est) between class prevalences.

    act, est may be counts or proportions: both are normalised to sum to 1
    first, then additively smoothed (QuaPy convention, eps = 1/(2N)) so that
    zero estimated prevalences give a finite KL.
    """
    act = np.asarray(act, dtype=float)
    est = np.clip(np.asarray(est, dtype=float), 0.0, None)  # EDM est can be tiny negative
    n = np.sum(act)
    p = act / n
    q = est / np.sum(est)
    if eps is None:
        eps = 1.0 / (2.0 * n) if n > 1 else 1e-6  # n<=1 → inputs already proportions
    p = (p + eps) / (1.0 + eps * num_classes)
    q = (q + eps) / (1.0 + eps * num_classes)
    return float(np.sum(p * np.log(p / q)))

def NKLD(act, est, num_classes):
    kld = KLD(act, est, num_classes)
    nkld = 2 * (np.exp(kld) / (1 + np.exp(kld))) - 1
    return nkld
            

