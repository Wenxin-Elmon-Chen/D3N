import numpy as np


def rescale_y(y_data_scaled, y_scaler):
    """Inverse-transform scaled outcomes using a fitted sklearn scaler."""
    if y_scaler is not None:
        n = y_data_scaled.shape[0]
        T = 1
        if y_data_scaled.ndim > 1:
            T = y_data_scaled.shape[1]
        else:
            y_data_scaled = np.expand_dims(y_data_scaled, 1)
        y_vec_scaled = np.reshape(y_data_scaled.copy(), (n * T, 1))
        y_vec_unscaled = y_scaler.inverse_transform(y_vec_scaled)
        y_data_unscaled = np.reshape(y_vec_unscaled, (n, T))

        if T == 1:
            y_data_unscaled = np.squeeze(y_data_unscaled)
        return y_data_unscaled
    return y_data_scaled
