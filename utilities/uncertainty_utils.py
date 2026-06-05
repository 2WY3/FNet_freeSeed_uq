import torch
import torch.nn.functional as F


def normalize_map(x, eps=1e-8):
    """
    x: [B, C, H, W]
    normalize each sample to [0, 1]
    """
    b = x.shape[0]
    flat = x.view(b, -1)
    x_min = flat.min(dim=1)[0].view(b, 1, 1, 1)
    x_max = flat.max(dim=1)[0].view(b, 1, 1, 1)
    return (x - x_min) / (x_max - x_min + eps)


def fftshift_2d(x):
    return torch.fft.fftshift(x, dim=(-2, -1))


def ifftshift_2d(x):
    return torch.fft.ifftshift(x, dim=(-2, -1))


def radial_frequency_grid_like(x):
    """
    x: [B, C, H, W]
    return: [1, 1, H, W]
    """
    _, _, h, w = x.shape
    fy = torch.fft.fftshift(
        torch.fft.fftfreq(h, d=1.0, device=x.device)
    ).view(1, 1, h, 1)
    fx = torch.fft.fftshift(
        torch.fft.fftfreq(w, d=1.0, device=x.device)
    ).view(1, 1, 1, w)
    r = torch.sqrt(fx ** 2 + fy ** 2)
    r = r / r.max().clamp_min(1e-8)
    return r


def gaussian_band_mask_like(x, center=0.18, width=0.65, eps=1e-6):
    r = radial_frequency_grid_like(x)
    center = float(center)
    width = float(width)
    mask = torch.exp(-((r ** 2 - center ** 2) / (width * r + eps)) ** 2)
    return mask.to(dtype=x.dtype)


def make_stochastic_noise_like(
    x,
    sigma=0.005,
    mode='freq',
    freq_center=0.18,
    freq_width=0.65,
):
    """
    x: [B, T, C, H, W] or [B, C, H, W]
    return same shape noise
    """
    original_shape = x.shape

    if x.dim() == 5:
        b, t, c, h, w = x.shape
        x_flat = x.reshape(b * t, c, h, w)
    else:
        x_flat = x

    if mode == 'pixel':
        noise = torch.randn_like(x_flat) * sigma

    elif mode == 'freq':
        eps = torch.randn_like(x_flat)
        eps_fft = fftshift_2d(torch.fft.fft2(eps, norm='ortho'))
        mask = gaussian_band_mask_like(
            x_flat,
            center=freq_center,
            width=freq_width,
        )
        noise = torch.fft.ifft2(
            ifftshift_2d(eps_fft * mask),
            norm='ortho'
        ).real
        noise = noise / noise.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        noise = noise * sigma

    elif mode == 'mixed':
        noise_pixel = torch.randn_like(x_flat)
        eps_fft = fftshift_2d(torch.fft.fft2(torch.randn_like(x_flat), norm='ortho'))
        mask = gaussian_band_mask_like(
            x_flat,
            center=freq_center,
            width=freq_width,
        )
        noise_freq = torch.fft.ifft2(
            ifftshift_2d(eps_fft * mask),
            norm='ortho'
        ).real
        noise = 0.5 * noise_pixel + 0.5 * noise_freq
        noise = noise / noise.std(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        noise = noise * sigma

    else:
        raise ValueError(f'Unknown noise mode: {mode}')

    if len(original_shape) == 5:
        noise = noise.view(original_shape)

    return noise


def image_uncertainty(samples):
    """
    samples: [K, B, C, H, W]
    return mean, std
    """
    mean = samples.mean(dim=0)
    std = samples.std(dim=0, unbiased=False)
    return mean, std


def frequency_uncertainty(samples, center=0.18, width=0.65):
    """
    samples: [K, B, C, H, W]
    return image-domain frequency uncertainty: [B, C, H, W]
    """
    k, b, c, h, w = samples.shape
    flat = samples.reshape(k * b, c, h, w)

    fft = fftshift_2d(torch.fft.fft2(flat, norm='ortho'))
    mag = torch.log1p(torch.abs(fft))
    mask = gaussian_band_mask_like(flat, center=center, width=width)
    mag = mag * mask

    mag = mag.view(k, b, c, h, w)
    mag_std = mag.std(dim=0, unbiased=False)

    # map frequency instability back to image-like heatmap
    # this is not reconstruction, only visualization/weight map
    freq_map = torch.fft.ifft2(
        ifftshift_2d(mag_std),
        norm='ortho'
    ).real.abs()

    return normalize_map(freq_map)


def flow_uncertainty(samples, mean, fnet):
    """
    samples: [K, B, C, H, W]
    mean: [B, C, H, W]
    fnet: optical flow network, expects two images
    return: [B, 1, H, W]
    """
    flows = []
    with torch.no_grad():
        for k in range(samples.shape[0]):
            flow = fnet(samples[k], mean)  # [B, 2, H, W]
            flows.append(flow)
    flows = torch.stack(flows, dim=0)  # [K, B, 2, H, W]
    flow_std = flows.std(dim=0, unbiased=False)  # [B, 2, H, W]
    flow_std = torch.sqrt((flow_std ** 2).sum(dim=1, keepdim=True))
    return normalize_map(flow_std)


def fuse_uncertainty(u_img, u_freq=None, u_flow=None, alpha=1.0, beta=1.0, gamma=1.0):
    u = alpha * normalize_map(u_img)

    if u_freq is not None:
        u = u + beta * normalize_map(u_freq)

    if u_flow is not None:
        u = u + gamma * normalize_map(u_flow)

    return normalize_map(u)


def spearman_corr_torch(a, b, eps=1e-8):
    """
    a, b: [B, C, H, W]
    return average Spearman correlation over batch
    """
    bsz = a.shape[0]
    a = a.view(bsz, -1)
    b = b.view(bsz, -1)

    a_rank = torch.argsort(torch.argsort(a, dim=1), dim=1).float()
    b_rank = torch.argsort(torch.argsort(b, dim=1), dim=1).float()

    a_rank = a_rank - a_rank.mean(dim=1, keepdim=True)
    b_rank = b_rank - b_rank.mean(dim=1, keepdim=True)

    corr = (a_rank * b_rank).sum(dim=1) / (
        torch.sqrt((a_rank ** 2).sum(dim=1)) *
        torch.sqrt((b_rank ** 2).sum(dim=1)) + eps
    )
    return corr.mean()