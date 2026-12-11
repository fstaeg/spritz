import awkward as ak

QCD_WEIGHT_CAP = 2.0
PDF_WEIGHT_CAP = 5.0
PS_WEIGHT_CAP = 2.0

def weights_capped(weight, cap):
    weight = ak.where(weight >  cap,  cap, weight)
    weight = ak.where(weight < -cap, -cap, weight)
    weight = ak.where((weight > 0) & (weight <  1 / cap),  1 / cap, weight)
    weight = ak.where((weight < 0) & (weight > -1 / cap), -1 / cap, weight)
    return weight

def theory_unc(events, variations, cap_weights):
    # QCD Scale 
    if "LHEScaleWeight" in ak.fields(events) and len(events.LHEScaleWeight) > 0:
        nVariations = len(events.LHEScaleWeight[0])

        qcd_weight = events.LHEScaleWeight
        if cap_weights:
            qcd_weight = weights_capped(qcd_weight, QCD_WEIGHT_CAP)

        #  8 weights: [0] muR=0.5 muF=0.5, [1] 0.5 1, [3] 1 0.5, [4]  1 2, [6]  2 1, [7]  2 2
        #  9 weights: [0] muR=0.5 muF=0.5, [1] 0.5 1, [3] 1 0.5, [5]  1 2, [7]  2 1, [8]  2 2
        # 18 weights: [0] muR=0.5 muF=0.5, [2] 0.5 1, [6] 1 0.5, [10] 1 2, [14] 2 1, [16] 2 2
        scale_indices = {
            8: {"muRmuF_down": 0, "muR_down": 1, "muF_down": 3, "muF_up": 4, "muR_up": 6, "muRmuF_up": 7},
            9: {"muRmuF_down": 0, "muR_down": 1, "muF_down": 3, "muF_up": 5, "muR_up": 7, "muRmuF_up": 8},
            18: {"muRmuF_down": 0, "muR_down": 2, "muF_down": 6, "muF_up": 10, "muR_up": 14, "muRmuF_up": 16},
        }

        if nVariations in scale_indices:
            for name, index in scale_indices[nVariations].items():
                events[f"weight_QCDScale_{name}"] = events.weight * qcd_weight[:, index]
                variations.register_variation(columns=["weight"], variation_name=f"QCDScale_{name}")

    # PDF and alphaS variations
    if "LHEPdfWeight" in ak.fields(events) and len(events.LHEPdfWeight) > 0:
        nVariations = len(events.LHEPdfWeight[0])
        
        pdf_weight = events.LHEPdfWeight
        if cap_weights:
            pdf_weight = weights_capped(pdf_weight, PDF_WEIGHT_CAP)
            
        for i in range(nVariations):
            events[f"weight_PDFWeight_{i}"] = events.weight * pdf_weight[:, i]
            variations.register_variation(columns=["weight"], variation_name=f"PDFWeight_{i}")

    # PS Weights
    if "PSWeight" in ak.fields(events) and len(events.PSWeight) > 0:
        nVariations = len(events.PSWeight[0])
        
        ps_weight = events.PSWeight
        if cap_weights:
            ps_weight = weights_capped(ps_weight, PS_WEIGHT_CAP)

        ps_indices = {"ISR_up": 0, "FSR_up": 1, "ISR_down": 2, "FSR_down": 3}

        if nVariations == 4:
            for name,index in ps_indices.items():
                events[f"weight_PSWeight_{name}"] = events.weight * ps_weight[:, index]
                variations.register_variation(columns=["weight"], variation_name=f"PSWeight_{name}")
    
    return events, variations
