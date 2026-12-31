# One Model, Three Clients

Can one diffusion model, trained once, serve three clients with very different needs just by changing how it generates images? This project trains a time-conditioned U-Net on Fashion-MNIST and compares DDPM, DDIM at six step counts, and a GAN on quality, variety, speed, cost and repeatability.

![One image as noise is added over 1,000 diffusion steps](docs/noise.png)

## Recommendations

| Client | Needs | Recommended | Why |
|---|---|---|---|
| Doodle | Speed and scale (≤ 0.25 s per image, ≥ 2 million images per GPU per day) | **GAN** | One network pass, far inside both targets. Only about 55% of images are confidently recognisable, so some outputs are visibly broken. |
| Northlight | Best quality and variety | **DDPM, 1,000 steps** | The best quality of every method, though it still misses the quality target set before the experiment. |
| Atelier | Exact repeatability | **DDIM, 50 steps** | Identical settings gave pixel-identical images, and it is about 20 times faster than DDPM. |

## Results

Quality distance compares generated images with real ones (lower is better; real images score 1.39). Confident share is the share of images a separately trained clothing classifier recognises with over 90% confidence.

| Method | Network passes | Quality distance | Confident share | Seconds per image |
|---|---|---|---|---|
| Real images | – | 1.39 | 75.8% | – |
| GAN | 1 | 19.8 | 54.6% | 0.0007 |
| DDIM | 2 | 328.8 | 10.8% | 0.007 |
| DDIM | 10 | 41.4 | 50.4% | 0.036 |
| DDIM | 20 | 21.5 | 55.2% | 0.087 |
| DDIM | 50 | 14.3 | 56.6% | 0.180 |
| DDIM | 100 | 14.4 | 56.6% | 0.348 |
| DDPM | 1,000 | **6.8** | **63.9%** | 3.620 |

- Quality improves sharply up to 50 DDIM steps, then stops: 100 steps took twice as long for no gain.
- The GAN showed no sign of mode collapse: class balance 0.989 against 0.999 for real images.

![Quality distance, variety and time per image against the number of denoising steps](docs/comparison.png)

![The same starting noise sampled with DDIM at 5, 20 and 50 steps](docs/ddim_steps.png)

![Samples from DDPM with 1,000 steps](docs/ddpm_1000.png)

## How it works

- **Data:** 60,000 training and 10,000 test images, padded to 32 × 32 and scaled to [−1, 1].
- **Diffusion model:** a U-Net with 3.7 million parameters, two skip connections and a sinusoidal time embedding, trained for 30 epochs to predict the added noise (1,000 steps, linear β schedule from 0.0001 to 0.02, Adam at 0.0002). Loss fell from 0.083 to 0.028.
- **Samplers:** full DDPM, and deterministic DDIM with 2, 5, 10, 20, 50 and 100 steps, all from the same trained network.
- **GAN:** a small generator and discriminator, as a one-pass baseline.
- **Evaluation:** a clothing classifier trained from scratch (91.0% test accuracy) acts as the judge for quality distance, confident share, class balance and variety. Repeatability is tested by running each sampler twice with the same seed.

## Run it

Open `one_model_three_clients.ipynb` in [Google Colab](https://colab.research.google.com/) and select a T4 GPU. Diffusion training takes about 40 minutes and GAN training about 8 minutes; the notebook can also load saved models.

## Limitations

- The success targets were set by us before the experiment, not supplied by real clients.
- Only one learning rate was tested.
- Results are for 32 × 32 grayscale images. Larger colour images would cost far more to generate.
- A classifier judge can be confident about a defective image, so the scores are a guide, not proof of quality.

MSc Artificial Intelligence capstone, Generative AI module, ECE Paris, 2026.
