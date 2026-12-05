import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular 
from scipy.optimize import minimize

""" 
The algo:
    # Training Data (x,y)
    # Apply kernel function
    # Construct covariance matrix k
    # Optimize hyperparameters 
    # Apply Gaussian conditional distribution formulas 
"""

# Kernel Function (for multiple features)
def rbf_kernel(x1, x2, lengthScale=1.0, signalVariance=1.0):
    squaredDistance = np.sum((x1-x2)**2)
    return signalVariance * np.exp(-squaredDistance / (2*lengthScale**2))

# Gaussian process Regression
class GaussianProcessRegression:

    def __init__(self, lengthScale = 1.0, signalVariance=1.0, noiseVariance=0.01, optimize=True):

        # Not necessary since I defined default values:
        # if min(lengthScale, signalVariance, noiseVariance) <= 0:
        #     raise ValueError("Hyperparameters must be positive")

        self.lengthScale = lengthScale
        self.signalVariance = signalVariance
        self.noiseVariance = noiseVariance
        self.kernel = rbf_kernel
        self.optimize = optimize
        self.jitter = 1e-8

    # Covariance matrix K
    def _covariance(self, params):
        length, signal, noise = params 
        K = self.kernel(self.X_train, self.X_train, length, signal)
        K += (noise + self.jitter) * np.eye(len(self.X_train)) # eye is for identity matrix I
        return K


    # Negative log likelihood - optimizing hyperparameters -- *******
    def _negativeLogLikelihood(self, log_params):
        K = self._covariance(np.exp(log_params))
        L, lower = cho_factor(K, lower=True)
        alpha = cho_solve((L, lower), self.y_train)
        n = len(self.y_train)
        return (0.5 * self.y_train @ alpha
                + np.log(np.diag(L)).sum()
                + 0.5 * n * np.log(2 * np.pi)
        )

 
    # Train the Model -- *******
    def fit(self, X, y):
        """Learn the hyperparameters and factor the training covariance"""
        
        # convert input object into ndarray w/o making a copy if input is already a valid array
        self.X_train = np.asarray(X, dtype=float) 

        # Ensure training data is always 2D matrix - reshape(-1 = auto determine rows, 1 column)
        if self.X_train.ndim == 1:
            self.X_train = self.X_train.reshape(-1, 1) 

        self.y_train = np.asarray(y, dtype=float).reshape(-1)

        # Not 2D matrix, not same size, empty training dataset
        if (self.X_train.ndim != 2 or len(self.X_train) != len(self.y_train) or not len(self.y_train)):
            raise ValueError("X and y must contain matching, nonempty samples")

        params = np.array([self.lengthScale, self.signalVariance, self.noiseVariance])
        self.optimizationResult = None

        # Optimize hyperparameters 
        if self.optimize:
            self.optimizationResult = minimize(
                self._negativeLogLikelihood, 
                np.log(params), 
                method='L-BFGS-B', 
                bounds=[(-9, 9)] * 3
            )

            if not self.optimizationResult.success:
                import warnings
                warnings.warn(
                    'Hyperparameter optimization did not converge; '
                    'using initial parameters.'
                )
            else:
                params = np.exp(self.optimizationResult.x)

        self.lengthScale, self.signalVariance, self.noiseVariance = params

        # Cholesky decomposition
        self.L = np.linalg.cholesky(self._covariance(params))
        self.alpha = cho_solve((self.L, True), self.y_train)
        return self


    # Make predictions 
    def predict(self, X, include_noise=False):
        """Return predictive mean and standard deviation for each input."""

        if not hasattr(self, 'L'):
            raise RuntimeError('Call fit before predict')

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, self.X_train.shape[1])

        # Covariance between training and testing inputs
        K_star = self.kernel(
            self.X_train,
            X,
            self.length_scale,
            self.signal_variance
        )

        # Predictive mean
        mean = K_star.T @ self.alpha

        # Predictive variance
        v = solve_triangular(self.L, K_star, lower=True)

        variance = np.maximum(
            self.signal_variance - np.sum(v**2, axis=0),
            0.0
        )

        if include_noise:
            variance += self.noise_variance

        return mean, np.sqrt(variance)

    # Evaluation Metrics
    def rmse(y_true, y_pred):
        return np.sqrt(
            np.mean(
                (np.asarray(y_true).ravel() - np.asarray(y_pred).ravel())**2
            )
        )


    def mae(y_true, y_pred):

        return np.mean(
            np.abs(
                np.asarray(y_true).ravel() - np.asarray(y_pred).ravel()
            )
        )


    def r2(y_true, y_pred):

        y = np.asarray(y_true).ravel()

        residual = np.sum((y - np.asarray(y_pred).ravel())**2)

        total = np.sum((y - y.mean())**2)

        return 1 - residual / total if total > 0 else (
            1.0 if residual == 0 else 0.0
        )


    def nlpd(y_true, y_pred, y_std):
        """Mean negative log predictive density; pass observation std."""

        variance = np.maximum(
            np.asarray(y_std).ravel()**2,
            1e-12
        )

        error = np.asarray(y_true).ravel() - np.asarray(y_pred).ravel()

        return np.mean(
            0.5 * (np.log(2 * np.pi * variance) + error**2 / variance)
        )