def kalmanA(measurements, dt):
    # Initialisieren
    x = np.array([measurements[0][0], 0,0, measurements[0][1], 0,0])
    P = np.array([[25, 0, 0, 0,0,0], [0, 16, 0, 0,0,0],[0,0,1,0,0,0] ,[0, 0, 0,25, 0,0], [0, 0,0, 0, 16,0],[0,0,0,0,0,1]])  # maxvelocity squared, pro zeitstep?
    Q = 0.0001 * np.array([[0.1, 0, 0, 0,0,0], [0, 1, 0, 0,0,0],[0,0,10,0,0,0], [0, 0,0, 0.1, 0,0],
                          [0, 0, 0,0, 1,0],[0,0,0,0,0,10]])  # je kleiner Q, desto glatter, aber desto weniger anpassung
    H = np.array([[1, 0,0,0, 0, 0], [0, 0,0, 1, 0,0]])
    F = np.array([[1, dt, 1/2*dt**2,0, 0,0 ], [0, 1, dt, 0,0,0],[0,0,1,0,0,0], [0, 0,0, 1, dt,1/2*dt**2], [0, 0, 0, 0,1,dt],[0,0,0,0,0,1]])
    R = np.array([[0.04, 0], [0, 0.04]])  # measurement error squared

    estimates = []
    estimates.append(x)

    # update
    for i in range(1, len(measurements)):
        x = F @ x
        P = F @ P @ F.T + Q

        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        z = np.array([measurements[i][0], measurements[i][1]])
        residual = (z - H @ x)
        x += K @ residual
        P = (np.identity(6) - K @ H) @ P
        estimates.append(x)
    return np.array(estimates)

def kalmanV(measurements, dt):
    #Initialisieren
    x = np.array([measurements[0][0],0,measurements[0][1],0])
    P = np.array([[25,0,0,0],[0,16,0,0],[0,0,25,0],[0,0,0,16]]) #maxvelocity squared, pro zeitstep?
    Q = 0.00*np.array([[0.1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.1, 0], [0, 0, 0, 1]]) # je kleiner Q, desto glatter, aber desto weniger anpassung
    H = np.array([[1,0,0,0],[0,0,1,0]])
    F = np.array([[1,dt,0,0,],[0,1,0,0],[0,0,1,dt],[0,0,0,1]])
    R = np.array([[0.04,0],[0,0.04]]) # measurement error squared

    estimates = []
    estimates.append(x)
    Ps = []
    #update
    for i in range(1,len(measurements)):
        x = F @ x
        P = F @ P @ F.T+Q

        S = H @ P @ H.T+R
        K = P @ H.T @np.linalg.inv(S)
        z = np.array([measurements[i][0],measurements[i][1]])
        residual = (z- H @ x)
        x += K @ residual
        P = (np.identity(4)-K @ H) @ P
        Ps.append( np.linalg.det(P))
        estimates.append(x)
    return np.array(estimates), Ps