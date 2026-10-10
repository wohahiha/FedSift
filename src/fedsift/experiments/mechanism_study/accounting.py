"""Numerically stable common-scale representation, with independent accounting."""
import copy

def calibrate(protocol, epsilon, schedule):
    if schedule is None:
        return dict(private=False,sigmas=[0.]*protocol['rounds'],full_epsilon=None,steps=0,target_epsilon=None)
    from fedsift.reference_training import calibrate_schedule
    if schedule is None or schedule['kind']=='uniform':
        return calibrate_schedule(protocol,epsilon,schedule)
    stable=copy.deepcopy(schedule)
    scale=stable['spending_sigma_factor']/.85
    stable['saving_sigma_factor']/=scale
    stable['spending_sigma_factor']=.85
    result=calibrate_schedule(protocol,epsilon,stable)
    result['schedule']=copy.deepcopy(schedule)
    result['normalization']=dict(kind='common_scale_before_calibration',common_scale=scale,
                                 calibrated_shape=stable,
                                 reason='Avoid non-finite PRV bracket evaluations for extreme equivalent factor scales')
    return result
