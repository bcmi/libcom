import numpy as np
import torch

from diffusers.pipelines.qwenimage21 import pipeline_qwenimage21 as qwen_pipeline


class QwenEditPipeline(qwen_pipeline.QwenImage21Pipeline):
    """Qwen Image pipeline that accepts an explicit size for each condition image."""

    @torch.no_grad()
    def __call__(
        self,
        *,
        prompt,
        image,
        height,
        width,
        condition_image_sizes,
        num_inference_steps,
        true_cfg_scale,
        generator,
        use_kv_cache=True,
    ):
        if not image or len(image) != len(condition_image_sizes):
            raise ValueError("Each condition image must have one explicit size")
        if true_cfg_scale != 1.0:
            raise ValueError("QwenEditPipeline supports true_cfg_scale=1.0")
        multiple_of = self.vae_scale_factor * 2
        if width % multiple_of or height % multiple_of:
            raise ValueError(f"Canvas dimensions must be multiples of {multiple_of}")

        self.check_inputs(prompt, height, width, None, ["latents"])
        images = []
        vae_images = []
        image_sizes = []
        for condition, size in zip(image, condition_image_sizes):
            condition_width, condition_height = size
            if (
                condition_width < multiple_of
                or condition_height < multiple_of
                or condition_width % multiple_of
                or condition_height % multiple_of
            ):
                raise ValueError(
                    f"Condition dimensions must be positive multiples of {multiple_of}: {size}"
                )
            if condition.mode != "RGBA":
                condition = condition.convert("RGBA")
            image_sizes.append((condition_width, condition_height))
            images.append(
                self.image_processor.resize(
                    condition, width=condition_width, height=condition_height
                )
            )
            vae_images.append(
                self.image_processor.preprocess(
                    condition, width=condition_width, height=condition_height
                ).unsqueeze(2)
            )

        self._attention_kwargs = {}
        self._current_timestep = None
        self._interrupt = False
        device = self._execution_device
        prompt_embeds, prompt_embeds_mask, image_pad_mask = self.encode_prompt(
            image=images,
            prompt=prompt,
            device=device,
            num_images_per_prompt=1,
        )

        num_channels_latents = self.transformer.config.in_channels
        latents, input_images_latents = self.prepare_latents(
            vae_images,
            1,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            None,
        )
        img_shapes = [
            [
                *[
                    (1, image_height // self.vae_scale_factor, image_width // self.vae_scale_factor)
                    for image_width, image_height in image_sizes
                ],
                (1, height // self.vae_scale_factor, width // self.vae_scale_factor),
            ]
        ]

        sigmas = self.config.sample_sigmas
        if sigmas is None:
            sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        mu = qwen_pipeline.calculate_shift(
            latents.shape[1],
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = qwen_pipeline.retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(
            len(timesteps) - num_inference_steps * self.scheduler.order, 0
        )
        self._num_timesteps = len(timesteps)
        image_pad_mask = torch.cat(
            [image_pad_mask, image_pad_mask.new_ones(image_pad_mask.shape[0], latents.shape[1] // 4)],
            dim=1,
        )

        cache_enabled = use_kv_cache and self.transformer.config.causal_condition
        cond_cache = (
            qwen_pipeline.QwenImage21KVCache(len(self.transformer.transformer_blocks))
            if cache_enabled
            else None
        )
        self.scheduler.set_begin_index(0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for index, timestep in enumerate(timesteps):
                if self.interrupt:
                    break
                self._current_timestep = timestep
                kv_mode = (
                    "extract" if cache_enabled and index == 0
                    else "cached" if cache_enabled
                    else None
                )
                model_input = latents
                if input_images_latents is not None:
                    model_input = torch.cat([input_images_latents, latents], dim=1)
                timestep_batch = timestep.expand(latents.shape[0]).to(latents.dtype)
                with self.transformer.cache_context("cond"):
                    noise_pred = self.transformer(
                        hidden_states=model_input,
                        timestep=timestep_batch / 1000,
                        encoder_hidden_states=prompt_embeds,
                        encoder_hidden_states_mask=prompt_embeds_mask,
                        img_shapes=img_shapes,
                        img_mask=image_pad_mask,
                        attention_kwargs=self.attention_kwargs,
                        kv_cache=cond_cache,
                        kv_cache_mode=kv_mode,
                        return_dict=False,
                    )[0]
                noise_pred = noise_pred[:, -latents.size(1):]
                latents_dtype = latents.dtype
                latents = self.scheduler.step(
                    noise_pred, timestep, latents, return_dict=False
                )[0]
                if latents.dtype != latents_dtype and torch.backends.mps.is_available():
                    latents = latents.to(latents_dtype)
                if index == len(timesteps) - 1 or (
                    index + 1 > num_warmup_steps
                    and (index + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()
                if qwen_pipeline.XLA_AVAILABLE:
                    qwen_pipeline.xm.mark_step()

        self._current_timestep = None
        latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
        latents = latents.to(self.vae.dtype)
        latents_mean = torch.tensor(self.vae.config.latents_mean).view(
            1, self.vae.config.z_dim, 1, 1, 1
        ).to(latents.device, latents.dtype)
        latents_std = torch.tensor(self.vae.config.latents_std).view(
            1, self.vae.config.z_dim, 1, 1, 1
        ).to(latents.device, latents.dtype)
        image = self.vae.decode(
            latents * latents_std + latents_mean, return_dict=False
        )[0][:, :, 0]
        image = self.image_processor.postprocess(image, output_type="pil")
        self.maybe_free_model_hooks()
        return qwen_pipeline.QwenImagePipelineOutput(images=image)
