"""Smoke test: JPype -> JIDT jar, validated against analytic Gaussian MI/TE."""
import numpy as np, jpype, jpype.imports, os
JAR = os.path.join(os.path.dirname(__file__), "..", "lib", "infodynamics.jar")
if not jpype.isJVMStarted():
    jpype.startJVM(jpype.getDefaultJVMPath(), "-ea", f"-Djava.class.path={os.path.abspath(JAR)}")
from infodynamics.measures.continuous.kraskov import MutualInfoCalculatorMultiVariateKraskov1 as KSG
from infodynamics.measures.continuous.gaussian import MutualInfoCalculatorMultiVariateGaussian as GMI
from infodynamics.measures.continuous.kraskov import TransferEntropyCalculatorKraskov as TEKSG

rng = np.random.default_rng(1)
n = 3000
for rho in (0.0, 0.3, 0.6, 0.9):
    x = rng.standard_normal(n); y = rho*x + np.sqrt(1-rho**2)*rng.standard_normal(n)
    true = -0.5*np.log(1-rho**2)
    out = []
    for C in (KSG, GMI):
        c = C(); 
        if C is KSG: c.setProperty("k","4")
        c.initialise(1,1); c.setObservations(jpype.JArray(jpype.JDouble,1)(x), jpype.JArray(jpype.JDouble,1)(y))
        out.append(c.computeAverageLocalOfObservations())
    print(f"rho={rho:.1f}  true={true:.4f}  KSG={out[0]:.4f}  Gauss={out[1]:.4f} nats")

# TE: y(t+1)=0.6 y(t)+0.5 x(t)+noise  => TE x->y > 0, y->x ~ 0
x = rng.standard_normal(n); y = np.zeros(n)
for t in range(n-1): y[t+1] = 0.6*y[t] + 0.5*x[t] + 0.5*rng.standard_normal()
for name,(s,d) in {"x->y":(x,y),"y->x":(y,x)}.items():
    te = TEKSG(); te.setProperty("k","4"); te.initialise(1)
    te.setObservations(jpype.JArray(jpype.JDouble,1)(s), jpype.JArray(jpype.JDouble,1)(d))
    print("TE", name, round(te.computeAverageLocalOfObservations(),4))
# auto-embedding available?
te = TEKSG(); te.setProperty("AUTO_EMBED_METHOD","MAX_CORR_AIS_DEST_ONLY"); te.setProperty("AUTO_EMBED_K_SEARCH_MAX","4"); te.setProperty("AUTO_EMBED_TAU_SEARCH_MAX","3")
te.initialise(1); te.setObservations(jpype.JArray(jpype.JDouble,1)(x), jpype.JArray(jpype.JDouble,1)(y)); 
print("auto-embed TE x->y:", round(te.computeAverageLocalOfObservations(),4), "k_hist=", te.getProperty("k_HISTORY"), "tau=", te.getProperty("k_TAU"))
