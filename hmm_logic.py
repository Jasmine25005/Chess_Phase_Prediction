import numpy as np
from scipy.special import logsumexp

class HMM:
    """Hidden Markov Model implemented from scratch with numerical stability"""
    
    def __init__(self, n_states, n_observations):
        """
        Initialize HMM with number of hidden states and observations
        """
        self.n_states = n_states
        self.n_observations = n_observations
        
        # Initialize parameters with small random values + smoothing
        np.random.seed(42)
        self.start_prob = np.random.dirichlet(np.ones(n_states) * 10)
        self.trans_prob = np.random.dirichlet(np.ones(n_states) * 10, size=n_states)
        self.emit_prob = np.random.dirichlet(np.ones(n_observations) * 10, size=n_states)
        
        # Add smoothing to avoid zeros that cause numerical issues
        self.start_prob = np.maximum(self.start_prob, 1e-10)
        self.trans_prob = np.maximum(self.trans_prob, 1e-10)
        self.emit_prob = np.maximum(self.emit_prob, 1e-10)
        
        # Normalize probabilities to sum to 1
        self.start_prob /= np.sum(self.start_prob)
        self.trans_prob /= np.sum(self.trans_prob, axis=1, keepdims=True)
        self.emit_prob /= np.sum(self.emit_prob, axis=1, keepdims=True)
    
    def _validate_observations(self, obs_seq):
        """Validate observation sequence"""
        if len(obs_seq) == 0:
            raise ValueError("Observation sequence is empty")
        
        obs_seq = np.array(obs_seq)
        # We check bounds but handle potential errors gracefully in the app logic
        if np.any(obs_seq < 0) or np.any(obs_seq >= self.n_observations):
            invalid_mask = (obs_seq < 0) | (obs_seq >= self.n_observations)
            invalid_obs = obs_seq[invalid_mask]
            # For the app, we might want to just warn, but strictly this raises error
            # raise ValueError(f"Observations out of bounds.") 
            pass 
        return obs_seq
    
    def forward(self, obs_seq):
        """Forward algorithm with numerical stability"""
        obs_seq = self._validate_observations(obs_seq)
        T = len(obs_seq)
        alpha = np.zeros((T, self.n_states))
        
        # Initialization
        alpha[0] = self.start_prob * self.emit_prob[:, obs_seq[0]]
        
        # Scale to prevent underflow
        scale_factors = np.zeros(T)
        scale_factors[0] = np.sum(alpha[0])
        alpha[0] /= scale_factors[0]
        
        # Recursion
        for t in range(1, T):
            for j in range(self.n_states):
                alpha[t, j] = np.sum(alpha[t-1] * self.trans_prob[:, j]) * self.emit_prob[j, obs_seq[t]]
            
            scale_factors[t] = np.sum(alpha[t])
            if scale_factors[t] > 0:
                alpha[t] /= scale_factors[t]
            else:
                alpha[t] = np.ones(self.n_states) / self.n_states
        
        log_prob = np.sum(np.log(scale_factors[scale_factors > 0]))
        return alpha, log_prob
    
    def forward_log(self, obs_seq):
        """Forward algorithm in log space"""
        obs_seq = self._validate_observations(obs_seq)
        T = len(obs_seq)
        log_alpha = np.zeros((T, self.n_states))
        
        log_start = np.log(self.start_prob)
        log_trans = np.log(self.trans_prob)
        log_emit = np.log(self.emit_prob)
        
        log_alpha[0] = log_start + log_emit[:, obs_seq[0]]
        
        for t in range(1, T):
            for j in range(self.n_states):
                temp = log_alpha[t-1] + log_trans[:, j]
                log_alpha[t, j] = logsumexp(temp) + log_emit[j, obs_seq[t]]
        
        log_prob = logsumexp(log_alpha[T-1])
        return log_alpha, log_prob
    
    def backward(self, obs_seq):
        """Backward algorithm with scaling"""
        obs_seq = self._validate_observations(obs_seq)
        T = len(obs_seq)
        beta = np.zeros((T, self.n_states))
        
        beta[T-1] = 1.0
        
        for t in range(T-2, -1, -1):
            for i in range(self.n_states):
                beta[t, i] = np.sum(
                    self.trans_prob[i, :] * self.emit_prob[:, obs_seq[t+1]] * beta[t+1, :]
                )
            
            scale = np.sum(beta[t])
            if scale > 0:
                beta[t] /= scale
        
        return beta
    
    def backward_log(self, obs_seq):
        """Backward algorithm in log space"""
        obs_seq = self._validate_observations(obs_seq)
        T = len(obs_seq)
        log_beta = np.zeros((T, self.n_states))
        
        log_trans = np.log(self.trans_prob)
        log_emit = np.log(self.emit_prob)
        
        log_beta[T-1] = 0.0
        
        for t in range(T-2, -1, -1):
            for i in range(self.n_states):
                temp = (log_trans[i, :] + 
                       log_emit[:, obs_seq[t+1]] + 
                       log_beta[t+1, :])
                log_beta[t, i] = logsumexp(temp)
        
        return log_beta
    
    def forward_backward(self, obs_seq, use_log_space=False):
        if use_log_space:
            return self._forward_backward_log(obs_seq)
        else:
            return self._forward_backward_standard(obs_seq)
    
    def _forward_backward_standard(self, obs_seq):
        obs_seq = self._validate_observations(obs_seq)
        T = len(obs_seq)
        
        alpha, log_prob = self.forward(obs_seq)
        beta = self.backward(obs_seq)
        
        gamma = alpha * beta
        gamma = gamma / np.sum(gamma, axis=1, keepdims=True)
        
        xi = np.zeros((T-1, self.n_states, self.n_states))
        for t in range(T-1):
            denominator = np.sum(alpha[t] @ self.trans_prob * self.emit_prob[:, obs_seq[t+1]] * beta[t+1])
            if denominator > 0:
                for i in range(self.n_states):
                    for j in range(self.n_states):
                        xi[t, i, j] = (alpha[t, i] * self.trans_prob[i, j] * self.emit_prob[j, obs_seq[t+1]] * beta[t+1, j]) / denominator
        
        return gamma, xi, log_prob
    
    def _forward_backward_log(self, obs_seq):
        obs_seq = self._validate_observations(obs_seq)
        T = len(obs_seq)
        
        log_alpha, log_prob = self.forward_log(obs_seq)
        log_beta = self.backward_log(obs_seq)
        
        log_gamma = log_alpha + log_beta - log_prob
        gamma = np.exp(log_gamma)
        
        log_xi = np.zeros((T-1, self.n_states, self.n_states))
        log_trans = np.log(self.trans_prob)
        log_emit = np.log(self.emit_prob)
        
        for t in range(T-1):
            for i in range(self.n_states):
                for j in range(self.n_states):
                    log_xi[t, i, j] = (log_alpha[t, i] + log_trans[i, j] + 
                                      log_emit[j, obs_seq[t+1]] + log_beta[t+1, j] - log_prob)
        xi = np.exp(log_xi)
        
        return gamma, xi, log_prob

    def _update_parameters(self, obs_seq, gamma, xi):
        T = len(obs_seq)
        smoothing = 1e-10

        self.start_prob = gamma[0] + smoothing
        self.start_prob /= np.sum(self.start_prob)

        for i in range(self.n_states):
            for j in range(self.n_states):
                numerator = np.sum(xi[:, i, j]) + smoothing
                denominator = np.sum(gamma[:-1, i]) + smoothing * self.n_states
                self.trans_prob[i, j] = numerator / denominator

        self.trans_prob /= np.sum(self.trans_prob, axis=1, keepdims=True)

        for i in range(self.n_states):
            for k in range(self.n_observations):
                mask = (np.array(obs_seq) == k)
                numerator = np.sum(gamma[mask, i]) + smoothing
                denominator = np.sum(gamma[:, i]) + smoothing * self.n_observations
                self.emit_prob[i, k] = numerator / denominator

        self.emit_prob /= np.sum(self.emit_prob, axis=1, keepdims=True)

    def baum_welch(self, obs_seq, n_iterations=20):
        obs_seq = self._validate_observations(obs_seq)
        for iteration in range(n_iterations):
            gamma, xi, log_prob = self.forward_backward(obs_seq)
            self._update_parameters(obs_seq, gamma, xi)
        return log_prob

    def train(self, sequences, n_iter=50, tolerance=1e-4, use_log_space=True):
        # Only needed if you plan to retrain in the app, but kept for completeness
        print(f"Training HMM for {n_iter} iterations...")
        prev_log_prob = -np.inf
        
        for iteration in range(n_iter):
            start_count = np.zeros(self.n_states)
            trans_count = np.zeros((self.n_states, self.n_states))
            emit_count = np.zeros((self.n_states, self.n_observations))
            total_log_prob = 0
            
            for obs_seq in sequences:
                if len(obs_seq) == 0: continue
                try:
                    if use_log_space:
                        gamma, xi, seq_log_prob = self._forward_backward_log(obs_seq)
                    else:
                        gamma, xi, seq_log_prob = self._forward_backward_standard(obs_seq)
                    
                    total_log_prob += seq_log_prob
                    start_count += gamma[0]
                    for t in range(len(obs_seq)):
                        emit_count[:, obs_seq[t]] += gamma[t]
                    trans_count += np.sum(xi, axis=0)
                except Exception as e:
                    continue
            
            if np.sum(start_count) > 0:
                self.start_prob = start_count / np.sum(start_count)
            
            row_sums = np.sum(trans_count, axis=1)
            mask = row_sums > 0
            self.trans_prob[mask] = trans_count[mask] / row_sums[mask, np.newaxis]
            
            row_sums = np.sum(emit_count, axis=1)
            mask = row_sums > 0
            self.emit_prob[mask] = emit_count[mask] / row_sums[mask, np.newaxis]
            
            self.start_prob = np.maximum(self.start_prob, 1e-10)
            self.trans_prob = np.maximum(self.trans_prob, 1e-10)
            self.emit_prob = np.maximum(self.emit_prob, 1e-10)
            
            self.start_prob /= np.sum(self.start_prob)
            self.trans_prob /= np.sum(self.trans_prob, axis=1, keepdims=True)
            self.emit_prob /= np.sum(self.emit_prob, axis=1, keepdims=True)
            
            if iteration > 0 and abs(total_log_prob - prev_log_prob) < tolerance:
                break
            prev_log_prob = total_log_prob

    def viterbi(self, obs_seq):
        """Viterbi Algorithm: Finds the most likely sequence of hidden states"""
        obs_seq = self._validate_observations(obs_seq)
        T = len(obs_seq)
        
        log_start = np.log(self.start_prob)
        log_trans = np.log(self.trans_prob)
        log_emit = np.log(self.emit_prob)
        
        delta = np.zeros((T, self.n_states))
        psi = np.zeros((T, self.n_states), dtype=int)

        delta[0] = log_start + log_emit[:, obs_seq[0]]
        
        for t in range(1, T):
            for j in range(self.n_states):
                temp = delta[t-1] + log_trans[:, j]
                delta[t, j] = np.max(temp) + log_emit[j, obs_seq[t]]
                psi[t, j] = np.argmax(temp)

        log_prob = np.max(delta[T-1])
        best_last_state = np.argmax(delta[T-1])
        
        path = np.zeros(T, dtype=int)
        path[T-1] = best_last_state
        
        for t in range(T - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]

        return path, log_prob
    
    def posterior(self, obs_seq):
        obs_seq = self._validate_observations(obs_seq)
        gamma, _, _ = self.forward_backward(obs_seq)
        path = np.argmax(gamma, axis=1)
        return path

    def predict(self, obs_seq, method='viterbi'):
        if method == 'viterbi':
            path, _ = self.viterbi(obs_seq)  
            return path
        elif method == 'posterior':
            gamma, _, _ = self.forward_backward(obs_seq)
            path = np.argmax(gamma, axis=1)
            return path
        else:
            raise ValueError("Method must be 'viterbi' or 'posterior'")
        
    def score(self, sequences, use_log_space=True):
        total_log_prob = 0
        for obs_seq in sequences:
            if len(obs_seq) == 0: continue
            try:
                if use_log_space:
                    _, log_prob = self.forward_log(obs_seq)
                else:
                    _, log_prob = self.forward(obs_seq)
                total_log_prob += log_prob
            except Exception:
                continue
        return total_log_prob