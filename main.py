

import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
from collections import namedtuple

# KF
# KF mit Rotation / Quaternions
# UKF usecase: radar mit distance, angle error
# Manöver:
# MMAE
# IMM

def main():
    duration = 10
    dt = 0.05
    factual = plane(duration,dt)
    measure = measureGPS(factual,0.2)
    t = np.arange(0,duration+dt,dt)

    alpha = optimizeWeighted(factual,measure)
    weight = weighted(measure,alpha)

    kfV = kalmanV(dt)
    kfV3 = kalmanV3(dt)
    kfA = kalmanA(dt)

    for i in range(0, len(measure)):
        kfV.update(measure[i])
        kfV3.update(measure[i])
        kfA.update(measure[i])


    #modeProbs = [0.7,0.3] # mode straight, accelerate
    #markov = np.array([[0.97, 0.03], [0.05, 0.95]])
    #cbar = modeProbs @ markov
#
    meanXs = []
    meanYs = []
    meanVxs = []
    meanVys = []
    weights = []
    #for i in range(0, 3):
#
    #for i in range(0, len(measure)):
        #kfV3.update(measure[i])
        #kfA.update(measure[i])
        #L = np.array([kfV3.likelihood,kfA.likelihood])
        #print("L:",kfV3.likelihood)
        #modeProbs = cbar * L
        #modeProbs /= sum(modeProbs)
        #cbar = modeProbs @ markov
        #omega = np.zeros((2,2))
        #for i in range(2):
        #    for j in range(2):
        #        omega[i,j]=(markov[i,j]*modeProbs[i])/cbar[j]
        #print("L:",L)print("omega: ",omega)
        #weightV = omega[0,0]/(omega[1,1]+omega[0,0])
#
        #print(weightV)
        #print (kfV3.x)
        #print(kfV3.P)
#
        #xm = weightV*kfV3.x + (1-weightV)*kfA.x
        #Pm = weightV*kfV3.P + (1-weightV)*kfA.P
        #print(xm)
        #print(Pm)
    #    print("weightV",weightV)
    #    meanX = weightV*kfV.x[0]+(1-weightV)*kfA.x[0]
    #    meanY = weightV*kfV.x[2]+(1-weightV)*kfA.x[3]
    #    meanVx = weightV * kfV.x[1] + (1 - weightV) * kfA.x[1]
    #    meanVy = weightV * kfV.x[3] + (1 - weightV) * kfA.x[4]
    #    meanXs.append(meanX)
    #    meanYs.append(meanY)
    #    meanVxs.append(meanVx)
    #    meanVys.append(meanVy)
    #    weights.append(weightV)
    #    kfV.injectX([meanX,kfV.x[1],meanY,kfV.x[3]])
    #    kfA.injectX([meanX,kfA.x[1],kfA.x[2],meanY,kfA.x[4],kfA.x[5]])

    kalmV = np.array(kfV.estimates)
    kalmV3 = np.array(kfV3.estimates)
    kalmA = np.array(kfA.estimates)

    #print("Error Weighted:",calcError(factual,weight))
    #print("Error KalmanV:",calcError(factual,np.array([kalmV.T[0],kalmV.T[2]]).T))
    #print("Error KalmanA:",calcError(factual,np.array([kalmA.T[0],kalmA.T[3]]).T))
    #print (kalm)

    plt.scatter(measure.T[0],measure.T[1],color='gray')
    plt.plot(factual.T[0],factual.T[3],label='factual',color='black')
    ##plt.plot(weight.T[0],weight.T[1],label='Weighted')
    plt.plot(kalmV.T[0],kalmV.T[2],label='KalmanV',linewidth=1)
    plt.plot(kalmV3.T[0],kalmV3.T[3],label='KalmanV3',linewidth=1)
    plt.plot(kalmA.T[0], kalmA.T[3], label='KalmanA',linewidth=1)
    #plt.plot(meanXs,meanYs,label="IMM")
    plt.legend()
    plt.savefig('estimates.png',dpi=1200)
    plt.close()

    #plt.plot(t,weights)
    #plt.savefig("weights.png")
    #plt.plot(t, kalmV.T[1], label='KalmanVx')
    #plt.plot(t, kalmV.T[3], label='KalmanVy')
    #plt.plot(t, kalmA.T[1], label='KalmanAx')
    #plt.plot(t, kalmA.T[4], label='KalmanAy')
    #plt.legend()
    #plt.savefig('velocity.png')
    #plt.close()
#
    #kalmV = np.array(kfV.likelihoods)
    #kalmA = np.array(kfA.likelihoods)
    #t = np.arange(0, duration+dt, dt)
    #plt.plot(t, kalmV, label='KalmanV')
    #plt.plot(t, kalmA, label='KalmanA')
    #plt.legend()
    #plt.savefig('likelihoods.png')
    #plt.close()


    #kalmV = np.array(kfV.residuals)
    #kalmA = np.array(kfA.residuals)
    #print(kalmV)
    #t = np.arange(0, duration, dt)
    #plt.plot(t, kalmV, label='KalmanV')
    #plt.plot(t, kalmA, label='KalmanA')
    #plt.legend()
    #plt.savefig('residuals.png')
    #plt.close()

def plane(t,dt):
    x = [[5,1,0,2,2,0]]
    for currentTime in np.arange(0,t,dt):
        accX = 0
        accY = 0
        if currentTime >3 and currentTime <4:
            accX = 1
            accY = -1
        posX = x[-1][0]+dt*x[-1][1]#+1/2*dt*x[-1][2]
        velX = x[-1][1]+dt*x[-1][2]
        posY = x[-1][3]+dt*x[-1][4]#+1/2*dt*x[-1][5]
        velY = x[-1][4]+dt*x[-1][5]
        x.append([posX,velX,accX,posY,velY,accY])
    x = np.array(x)
    return x

def measureGPS(factual,sigma):
    factT = factual.T
    noiseX = np.random.normal(loc=0,scale=sigma,size=len(factual))
    noiseY = np.random.normal(loc=0,scale=sigma,size=len(factual))
    return np.array([factT[0]+noiseX,factT[3]+noiseY]).T

def weighted(measurements, alpha):
    m = np.array(measurements).T
    mX = m[0]
    mY = m[1]
    estimates = [[mX[0],mY[0]]]
    for i in range(1,len(mX)):
        ex = alpha*mX[i]+(1-alpha)*estimates[-1][0]
        ey = alpha*mY[i]+(1-alpha)*estimates[-1][1]
        estimates.append([ex,ey])
    return np.array(estimates)

def calcError(factuals,estimates):
    error = 0
    for i in range(0,len(factuals)):
        fX = factuals[i][0]
        fY = factuals[i][3]
        eX = estimates[i][0]
        eY = estimates[i][1]
        error += (fX-eX)**2+(fY-eY)**2
    error /= len(factuals)
    error = np.sqrt(error)
    return error

def optimizeWeighted(factuals,measurements):
    besterror = 10000
    bestalpha = 0
    for i in np.arange(0,1,0.01):
        w = weighted(measurements,i)
        e = calcError(factuals,w)
        if e < besterror:
            bestalpha = i
            besterror = e
    return bestalpha



class KalmanFilter:
    def __init__(self,P,Q,H,F,R):
        self.x = None
        self.P = P
        self.Q = Q
        self.H = H
        self.F = F
        self.R = R
        self.S = None
        self.tempS = None
        self.dimx = len(P)
        self.estimates = []
        self.Ps = []
        self.residuals = []
        self.likelihoods = []
        self.meanX = None
        self.likelihood = None

    def update(self,z):
        if self.estimates == []:
            self.x = z @ self.H
            self.estimates.append(self.x)
            self.P = self.F @ self.P @ self.F.T + self.Q
            self.S = self.H @ self.P @ self.H.T + self.R
            #print("z",z)
            #print("h@x",self.H @ self.x)
            #print("S",self.S)
            self.tempS = [self.S[0,0],self.S[1,1]]
            #print("tempS",self.tempS)
            #print("L",np.exp(sp.stats.multivariate_normal.logpdf(z, self.H @ self.x, self.tempS)))
            self.likelihood = np.exp(sp.stats.multivariate_normal.logpdf(z, self.H @ self.x, self.tempS))
            #self.likelihood = np.exp(sp.stats.multivariate_normal.logpdf(z, self.H @ self.x, self.S))
            #print("likelihood",self.likelihood)
            self.likelihoods.append(self.likelihood)
            return
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        self.S = self.H @ self.P @ self.H.T + self.R
        self.K = self.P @ self.H.T @ np.linalg.inv(self.S)
        self.z = np.array(z)
        self.residual = (self.z - self.H @ self.x)
        self.residuals.append(np.abs(self.residual[0])+np.abs(self.residual[1]))
        self.x += self.K @ self.residual
        self.tempS = [self.S[0, 0], self.S[1, 1]]

        #print("z", z)
        #print("h@x", self.H @ self.x)
        #print("tempS", self.tempS)

        self.likelihood = np.exp(sp.stats.multivariate_normal.logpdf(z, self.H @ self.x, self.tempS))
        #print ("internal likelihood",self.likelihood)
        #self.likelihood = np.exp(sp.stats.multivariate_normal.logpdf(z, self.H @ self.x, self.S))
        self.likelihoods.append(self.likelihood)        #noise zu hoch? wahrscheinlichkeit wird 0.
        self.P = (np.identity(self.dimx) - self.K @ self.H) @ self.P
        self.Ps.append(self.P)
        self.estimates.append(self.x)
        return

    def injectX(self,x):
        self.x = np.array(x)

def kalmanV(dt):
    P = np.diag([25,16,25,16])
    Q = 0.001*np.array([[0.1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.1, 0], [0, 0, 0, 1]]) # je kleiner Q, desto glatter, aber desto weniger anpassung
    H = np.array([[1,0,0,0],[0,0,1,0]])
    F = np.array([[1,dt,0,0,],[0,1,0,0],[0,0,1,dt],[0,0,0,1]])
    R = np.diag([0.04,0.04])

    kf = KalmanFilter(P, Q, H, F, R)
    return kf

def kalmanV3(dt):
    P = np.diag([25,16,0,25,16,0])
    Q = 0.01*np.diag([0.1,1,0,0.1,1,0])  # je kleiner Q, desto glatter, aber desto weniger anpassung
    H = np.array([[1, 0, 0, 0,0,0], [0,0,0, 1, 0,0]])
    F = np.array([[1, dt, 0, 0,0,0 ], [0, 1, 0, 0,0,0], [0,0,0,0,0,0],[0,0, 0, 1, dt,0], [0,0, 0, 0, 1,0],[0,0,0,0,0,0]])
    R = np.diag([0.04,0.04])  # measurement error squared

    kf = KalmanFilter(P, Q, H, F, R)
    return kf

def kalmanA(dt):
    P =np.diag([25,16,1,25,16,1])
    Q = 0.001 * np.diag([0.1,1,10,0.1,1,10])
    H = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]])
    F = np.array(
        [[1, dt, 1 / 2 * dt ** 2, 0, 0, 0],
         [0, 1, dt, 0, 0, 0],
         [0, 0, 1, 0, 0, 0],
         [0, 0, 0, 1, dt, 1 / 2 * dt ** 2],
         [0, 0, 0, 0, 1, dt],
         [0, 0, 0, 0, 0, 1]])
    R = np.diag([0.04,0.04])  # measurement error squared
    kf = KalmanFilter(P,Q,H,F,R)
    return kf


def gauss():
    gaussian = namedtuple('Gaussian', ['mean', 'var'])
    gaussian.__repr__ = lambda s: '(={:.3f}, ² = {:.3f})'.format(s[0], s[1])
    g1 = gaussian(3.4, 10.1)
    g2 = gaussian(mean=4.5, var=0.2 ** 2)
    print(g1)
    print(g2)

    def gaussian_multiply(g1, g2):
        mean = (g1.var * g2.mean + g2.var * g1.mean) / (g1.var + g2.var)
        variance = (g1.var * g2.var) / (g1.var + g2.var)
        return gaussian(mean, variance)

    print(gaussian_multiply(g1, g2))


if __name__ == "__main__":
    main()