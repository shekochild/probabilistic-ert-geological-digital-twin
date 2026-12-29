"""Four-input individual-source 2.5D ERT PINN."""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class ERT_PINN(nn.Module):

    def __init__(self, input_dim=4, hidden_dim=64, num_hidden_layers=4, output_dim=1):
        super().__init__()
        if input_dim != 4:
            raise ValueError('Use four inputs: [x, y, x_source, log10(k)].')
        layers = [nn.Linear(4, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, output_dim)]
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class ERTDataset(Dataset):

    def __init__(self, X, Y):
        self.X = np.asarray(X, np.float32)
        self.Y = np.asarray(Y, np.float32)
        if self.X.ndim != 2 or self.X.shape[1] != 4 or self.Y.shape != (len(self.X), 1):
            raise ValueError('Expected X (n,4) and Y (n,1).')
        if not np.isfinite(self.X).all() or not np.isfinite(self.Y).all():
            raise ValueError('Dataset contains non-finite values.')

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return (torch.from_numpy(self.X[i]), torch.from_numpy(self.Y[i]))

def create_data_loader(X, Y, batch_size=2048, shuffle=True, num_workers=0, pin_memory=False):
    return DataLoader(ERTDataset(X, Y), batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)

def _t(a, ref):
    return torch.as_tensor(a, dtype=ref.dtype, device=ref.device)

def _sc(s, X):
    xm, xs = (_t(s['X_mean'], X).reshape(1, 4), _t(s['X_std'], X).reshape(1, 4))
    ym, ys = (_t(s['Y_mean'], X).reshape(1, 1), _t(s['Y_std'], X).reshape(1, 1))
    if torch.any(xs == 0) or torch.any(ys == 0):
        raise ValueError('Scaler std must be nonzero.')
    return (xm, xs, ym, ys)

def data_loss(predictions, targets):
    return torch.mean((predictions - targets) ** 2)

def physical_inputs(X_normalized, scalers):
    xm, xs, _, _ = _sc(scalers, X_normalized)
    return X_normalized * xs + xm

def potential_and_gradient(model, X_normalized, scalers):
    X = X_normalized.detach().clone().requires_grad_(True)
    _, xs, ym, ys = _sc(scalers, X)
    V = model(X) * ys + ym
    g = torch.autograd.grad(V.sum(), X, create_graph=True)[0]
    return (V, g[:, 0:1] / xs[:, 0:1], g[:, 1:2] / xs[:, 1:2])

def physics_residual(model, X_normalized, scalers):
    """Source-free PDE: V_xx + V_yy - k^2 V = 0."""
    X = X_normalized.detach().clone().requires_grad_(True)
    xm, xs, ym, ys = _sc(scalers, X)
    V = model(X) * ys + ym
    g = torch.autograd.grad(V.sum(), X, create_graph=True)[0]
    vx, vy = (g[:, 0:1] / xs[:, 0:1], g[:, 1:2] / xs[:, 1:2])
    vxx = torch.autograd.grad(vx.sum(), X, create_graph=True)[0][:, 0:1] / xs[:, 0:1]
    vyy = torch.autograd.grad(vy.sum(), X, create_graph=True)[0][:, 1:2] / xs[:, 1:2]
    logk = X[:, 3:4] * xs[:, 3:4] + xm[:, 3:4]
    k = torch.pow(10.0, logk)
    return vxx + vyy - k.square() * V

def physics_loss(model, X_physics, scalers):
    return torch.mean(physics_residual(model, X_physics, scalers) ** 2)

def test_physics_residual(model, X_batch, scalers):
    r = physics_residual(model, X_batch, scalers)
    return {'residual_shape': tuple(r.shape), 'residual_mse': r.square().mean().detach().item(), 'finite': bool(torch.isfinite(r).all()), 'device': str(r.device)}

def interface_loss(model, X_interface_1, X_interface_2, sigma_1, sigma_2, normal_vectors, scalers):
    V1, gx1, gy1 = potential_and_gradient(model, X_interface_1, scalers)
    V2, gx2, gy2 = potential_and_gradient(model, X_interface_2, scalers)
    n = _t(normal_vectors, V1)
    s1 = _t(sigma_1, V1).reshape(-1, 1)
    s2 = _t(sigma_2, V2).reshape(-1, 1)
    if not len(V1) == len(V2) == len(n) == len(s1) == len(s2):
        raise ValueError('Interface array lengths differ.')
    j1 = s1 * (gx1 * n[:, 0:1] + gy1 * n[:, 1:2])
    j2 = s2 * (gx2 * n[:, 0:1] + gy2 * n[:, 1:2])
    lp = (V1 - V2).square().mean()
    lj = (j1 - j2).square().mean()
    return {'potential_loss': lp, 'current_loss': lj, 'total_interface_loss': lp + lj}

def boundary_loss(model, X_top_boundary, top_normals, scalers):
    """Homogeneous Neumann condition on top boundary only."""
    if len(X_top_boundary) == 0:
        return next(model.parameters()).new_zeros(())
    _, gx, gy = potential_and_gradient(model, X_top_boundary, scalers)
    n = _t(top_normals, gx)
    return (gx * n[:, 0:1] + gy * n[:, 1:2]).square().mean()

def mixed_boundary_loss(model, X_mixed_boundary, mixed_normals, sigma_boundary, alpha_boundary, scalers):
    """pyGIMLi Robin condition: sigma*dV/dn + alpha*V = 0."""
    if len(X_mixed_boundary) == 0:
        return next(model.parameters()).new_zeros(())
    V, gx, gy = potential_and_gradient(model, X_mixed_boundary, scalers)
    n = _t(mixed_normals, V)
    sig = _t(sigma_boundary, V).reshape(-1, 1)
    alpha = _t(alpha_boundary, V).reshape(-1, 1)
    if not len(V) == len(n) == len(sig) == len(alpha):
        raise ValueError('Mixed boundary array lengths differ.')
    dn = gx * n[:, 0:1] + gy * n[:, 1:2]
    return (sig * dn + alpha * V).square().mean()

def combined_pinn_loss(model, X_data, Y_data, X_physics, X_interface_1, X_interface_2, sigma_1, sigma_2, interface_normals, X_top_boundary, top_normals, scalers, X_mixed_boundary=None, mixed_normals=None, sigma_boundary=None, alpha_boundary=None, lambda_data=1.0, lambda_physics=1.0, lambda_interface=1.0, lambda_boundary=1.0, lambda_mixed=1.0):
    ld = data_loss(model(X_data), Y_data)
    lp = physics_loss(model, X_physics, scalers)
    it = interface_loss(model, X_interface_1, X_interface_2, sigma_1, sigma_2, interface_normals, scalers)
    lb = boundary_loss(model, X_top_boundary, top_normals, scalers)
    if X_mixed_boundary is None:
        lm = ld.new_zeros(())
    else:
        if any((v is None for v in (mixed_normals, sigma_boundary, alpha_boundary))):
            raise ValueError('Supply all mixed-boundary arrays.')
        lm = mixed_boundary_loss(model, X_mixed_boundary, mixed_normals, sigma_boundary, alpha_boundary, scalers)
    total = lambda_data * ld + lambda_physics * lp + lambda_interface * it['total_interface_loss'] + lambda_boundary * lb + lambda_mixed * lm
    return {'total_loss': total, 'data_loss': ld, 'physics_loss': lp, 'potential_interface_loss': it['potential_loss'], 'current_interface_loss': it['current_loss'], 'interface_loss': it['total_interface_loss'], 'boundary_loss': lb, 'mixed_boundary_loss': lm}

def create_optimizer(model, learning_rate=0.001, weight_decay=1e-06):
    return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

def create_scheduler(optimizer, step_size=100, gamma=0.5):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

def get_training_config():
    return {'epochs': 500, 'batch_size': 2048, 'learning_rate': 0.001, 'weight_decay': 1e-06, 'scheduler_step_size': 100, 'scheduler_gamma': 0.5, 'gradient_clip': 1.0, 'device': 'cpu'}

def initialize_training_history():
    return {k: [] for k in ('train_total_loss', 'train_data_loss', 'train_physics_loss', 'train_interface_loss', 'train_boundary_loss', 'train_mixed_boundary_loss', 'val_data_loss', 'learning_rate')}

def validate_model(model, val_loader, device='cpu'):
    model.eval()
    ss = 0.0
    count = 0
    with torch.no_grad():
        for x, y in val_loader:
            e = model(x.to(device)) - y.to(device)
            ss += e.square().sum().item()
            count += y.numel()
    if not count:
        raise ValueError('Validation loader is empty.')
    mse = ss / count
    return {'validation_mse': mse, 'validation_rmse': float(np.sqrt(mse))}

def save_pinn_checkpoint(path, model, optimizer, epoch, validation_loss, history):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'epoch': int(epoch), 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'validation_loss': float(validation_loss), 'history': history}, path)
    return path

def load_pinn_checkpoint(path, model, optimizer=None, device='cpu'):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    c = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(c['model_state_dict'])
    if optimizer is not None and 'optimizer_state_dict' in c:
        optimizer.load_state_dict(c['optimizer_state_dict'])
    return {'epoch': c['epoch'], 'validation_loss': c['validation_loss'], 'history': c.get('history', {})}
