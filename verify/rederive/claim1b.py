import pickle, numpy as np
b = pickle.load(open('third_party/SUTURE/suture/packs/scale_bundle.pkl','rb'))
inst = b['instances'][7]
print(inst['name'])
c = inst['channels'][0.5]
print(type(c['T']), len(c['T']), c['p_ro'])
T = c['T']
print(type(T[0]), np.shape(T[0]))
th = np.asarray(inst['params'])
np.set_printoptions(precision=4, suppress=True, linewidth=200)
for t in [0,1,2,3,5,7]:
    print('t',t, inst['chain'][t], 'theta',th[t],'sin2',np.sin(th[t])**2)
    print(np.asarray(T[t]))
# convention check over all instances and transitions: T[t][?] off-diagonal between 01 and 10 vs sin^2(theta)
worst = 0
for inst in b['instances']:
    T = inst['channels'][0.5]['T']; th = np.asarray(inst['params'])
    for t in range(len(th)):
        M = np.asarray(T[t])
        s = np.sin(th[t])**2
        # try both index orientations: M[x,y] or M[y,x]; states 1 (01) and 2 (10)
        d = min(abs(M[1,2]-s), abs(M[2,1]-s))
        worst = max(worst, max(abs(M[1,2]-s), abs(M[2,1]-s)))
print('max |T[01<->10] - sin^2(theta)| at lam=0.5 over all instances/transitions:', worst)
