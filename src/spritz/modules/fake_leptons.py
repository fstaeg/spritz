import awkward as ak
import numpy as np
import scipy as sc
import json

def erf(x, a, b, c, d):
    return a-b*sc.special.erf((x-c)/d)

def logistic(x, a, b, c, d):
    return a+b/(1+np.exp((x-c)/d))

def transfer_factor(x, parameters, model="nominal", variation="nominal"):
    if model not in parameters:
        return np.ones_like(x)

    param, cov = parameters[model]["parameters"], parameters[model]["covariance"]
    nominal = erf(x, *param)

    if variation in ["up","down"]:
        # compute uncertainty
        rng = np.random.default_rng(seed=0)
        param_b = rng.multivariate_normal(param, cov, size=1000)
        err = np.std([erf(x, *p) for p in param_b], axis=0)
        
        if variation == "up":
            return nominal + err
        if variation == "down":
            return nominal - err
    
    elif variation == "nominal":
        return nominal
    
    else:
        return np.ones_like(x)


def fakes_reweight(events, variation_name, parameters):
    if variation_name == "fakes_before":
        return ak.ones_like(events.weight)

    if variation_name == "fakes_systematic":
        model = "systematic"
    else:
        model = "nominal"
    
    if variation_name == "fakes_param_up":
        variation = "up"
    elif variation_name == "fakes_param_down":
        variation = "down"
    else:
        variation = "nominal"

    mll = (events.Lepton[:, 0] + events.Lepton[:, 1]).mass

    return transfer_factor(mll, parameters, model, variation)


def get_fake_weights(variations, cfg):
    with open(cfg["fakesRW"], "r") as f:
        parameters = json.load(f)

    variations.register_variation([], "fakes_param_up")
    variations.register_variation([], "fakes_param_down")
    variations.register_variation([], "fakes_systematic")
    variations.register_variation([], "fakes_before")

    return variations, parameters


