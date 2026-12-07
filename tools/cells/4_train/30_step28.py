P_pe = C.sig(C.tta_logit(S["pe"], TTA)); AUX_pe = C.tta_aux(S["pe"], TTA)
G_PE = C.gold_pe(store, P_pe, AUX_pe["sev"], S["pe"], name=C.A["name"], B=1000)
