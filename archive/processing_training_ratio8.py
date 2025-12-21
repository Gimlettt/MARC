from typing import List, Union

from ...feature_extraction_utils import BatchFeature
from ...image_utils import ImageInput, VideoInput
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack, VideosKwargs
from ...tokenization_utils_base import PreTokenizedInput, TextInput
import math


class Qwen2_5_VLVideosProcessorKwargs(VideosKwargs, total=False):
    fps: Union[List[float], float]


class Qwen2_5_VLProcessorKwargs(ProcessingKwargs, total=False):
    videos_kwargs: Qwen2_5_VLVideosProcessorKwargs
    _defaults = {
        "text_kwargs": {
            "padding": False,
        },
        "videos_kwargs": {"fps": 2.0},
    }


class Qwen2_5_VLProcessor(ProcessorMixin):
    r"""
    Constructs a Qwen2.5-VL processor which wraps a Qwen2.5-VL image processor and a Qwen2 tokenizer into a single processor.
    [`Qwen2_5_VLProcessor`] offers all the functionalities of [`Qwen2_5_VLImageProcessor`] and [`Qwen2TokenizerFast`]. See the
    [`~Qwen2_5_VLProcessor.__call__`] and [`~Qwen2_5_VLProcessor.decode`] for more information.
    Args:
        image_processor ([`Qwen2_5_VLImageProcessor`], *optional*):
            The image processor is a required input.
        tokenizer ([`Qwen2TokenizerFast`], *optional*):
            The tokenizer is a required input.
        chat_template (`str`, *optional*): A Jinja template which will be used to convert lists of messages
            in a chat into a tokenizable string.
    """

    attributes = ["image_processor", "tokenizer"]
    valid_kwargs = ["chat_template"]

    image_processor_class = "Qwen2_5_VLImageProcessor"
    tokenizer_class = ("Qwen2Tokenizer", "Qwen2TokenizerFast")

    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        self.image_token = "<|image_pad|>" if not hasattr(tokenizer, "image_token") else tokenizer.image_token
        self.video_token = "<|video_pad|>" if not hasattr(tokenizer, "video_token") else tokenizer.video_token
        super().__init__(image_processor, tokenizer, chat_template=chat_template)

    def __call__(
        self,
        images: ImageInput = None,
        text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
        videos: VideoInput = None,
        compress = False,
        **kwargs: Unpack[Qwen2_5_VLProcessorKwargs],
    ) -> BatchFeature:
        """
        Main method to prepare for the model one or several sequences(s) and image(s). This method forwards the `text`
        and `kwargs` arguments to Qwen2TokenizerFast's [`~Qwen2TokenizerFast.__call__`] if `text` is not `None` to encode
        the text. To prepare the vision inputs, this method forwards the `vision_infos` and `kwrags` arguments to
        Qwen2_5_VLImageProcessor's [`~Qwen2_5_VLImageProcessor.__call__`] if `vision_infos` is not `None`.

        Args:
            images (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor`, `List[PIL.Image.Image]`, `List[np.ndarray]`, `List[torch.Tensor]`):
                The image or batch of images to be prepared. Each image can be a PIL image, NumPy array or PyTorch
                tensor. Both channels-first and channels-last formats are supported.
            text (`str`, `List[str]`, `List[List[str]]`):
                The sequence or batch of sequences to be encoded. Each sequence can be a string or a list of strings
                (pretokenized string). If the sequences are provided as list of strings (pretokenized), you must set
                `is_split_into_words=True` (to lift the ambiguity with a batch of sequences).
            videos (`np.ndarray`, `torch.Tensor`, `List[np.ndarray]`, `List[torch.Tensor]`):
                The image or batch of videos to be prepared. Each video can be a 4D NumPy array or PyTorch
                tensor, or a nested list of 3D frames. Both channels-first and channels-last formats are supported.
            return_tensors (`str` or [`~utils.TensorType`], *optional*):
                If set, will return tensors of a particular framework. Acceptable values are:
                - `'tf'`: Return TensorFlow `tf.constant` objects.
                - `'pt'`: Return PyTorch `torch.Tensor` objects.
                - `'np'`: Return NumPy `np.ndarray` objects.
                - `'jax'`: Return JAX `jnp.ndarray` objects.

        Returns:
            [`BatchFeature`]: A [`BatchFeature`] with the following fields:

            - **input_ids** -- List of token ids to be fed to a model. Returned when `text` is not `None`.
            - **attention_mask** -- List of indices specifying which tokens should be attended to by the model (when
              `return_attention_mask=True` or if *"attention_mask"* is in `self.model_input_names` and if `text` is not
              `None`).
            - **pixel_values** -- Pixel values to be fed to a model. Returned when `images` is not `None`.
            - **pixel_values_videos** -- Pixel values of videos to be fed to a model. Returned when `videos` is not `None`.
            - **image_grid_thw** -- List of image 3D grid in LLM. Returned when `images` is not `None`.
            - **video_grid_thw** -- List of video 3D grid in LLM. Returned when `videos` is not `None`.
            - **second_per_grid_ts** -- List of video seconds per time grid. Returned when `videos` is not `None`.
        """
        # this is just merging all the kwargs(for text, image and videos) together, so that we can pass them to the image processor and tokenizer
        output_kwargs = self._merge_kwargs(
            Qwen2_5_VLProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        if images is not None:
            image_inputs = self.image_processor(images=images, videos=None, **output_kwargs["images_kwargs"])
            image_grid_thw = image_inputs["image_grid_thw"]
        else:
            image_inputs = {}
            image_grid_thw = None
            
            
            
    
        
        if videos is not None: #videos[0](the first video, there could be a list of videos) is [(T,3,H,W),(),()], T is number of frames, 3 is RGB, H is height, W is width]
            
            # This step turns a video of (T, 3, H, W).let t= T/2(两个frames视为一个patch), h = H/14, w = W/14
            # then (t,  h,  w,  2, 3, 14, 14),then  (total_patches=t*h*w, 3, 2, 14, 14) then (total_patches, 1176) 1176是拉直的一个patch
            videos_inputs = self.image_processor(images=None, videos=videos, **output_kwargs["images_kwargs"])
            #here take down t,h,w for each videos so we could restore the video from patches    
            video_grid_thw = videos_inputs["video_grid_thw"]
            #fps for each video
            fps = output_kwargs["videos_kwargs"].pop("fps", 2.0)# if there isn't use 2, but ours is 1
            if isinstance(fps, (int, float)):
                second_per_grid_ts = [self.image_processor.temporal_patch_size / fps] * len(video_grid_thw)# this is just repeating 2/1 for num of videos times, compression won't affect this
            # we execute here, temporal_batch =2, so each patch is 2 frames. Each video turns in to a 3D grid of shage(t,h,w), each with a vector of 1176. This grid is also number of patches
            # we also want to know second per grid(per a vector of grid), temporal_patch_size(2) / fps, for positional encoding
            elif hasattr(fps, "__len__") and len(fps) == len(video_grid_thw):
                second_per_grid_ts = [self.image_processor.temporal_patch_size / tmp for tmp in fps]# for each video, we calculate the
            else:
                raise ValueError(
                    f"The length of fps ({len(fps) if hasattr(fps, '__len__') else fps}) must be equal to the length of video_grid_thw ({len(video_grid_thw)}) or fps should be a single number."
                )
            videos_inputs.update({"second_per_grid_ts": second_per_grid_ts})

        else:
            videos_inputs = {}
            video_grid_thw = None

        if not isinstance(text, list):
            text = [text]

        if image_grid_thw is not None:
            merge_length = self.image_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.image_token in text[i]:
                    text[i] = text[i].replace(
                        self.image_token,
                        "<|placeholder|>" * (image_grid_thw[index].prod() // merge_length),
                        1,
                    )
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.image_token)
                
                

        ######change here to avoid wrong number of video_token place holder after compression###############
        # we modify the placeholder in the prompt for later inserting tokens after ViT. To disable the merge, we don't need to change here
        
        # with open("/mnt/nas/zhuorui/Video-R1/flag.txt", "r") as f:
        #     flag = float(f.read().strip())
        # # —— 从文件读取压缩比 ——
        if compress:

            txt_path = "ratio_8.txt"
            def read_compress_ratio(txt_path):
                    with open(txt_path, "r") as f:
                        ratio = float(f.read().strip())
                    print("processing compressing video",ratio)
                    return ratio
        
            if video_grid_thw is not None:
                compress_ratio = read_compress_ratio(txt_path)
                
                merge_length = self.image_processor.merge_size**2# if merge_size = 2, we need to merge 2x2 patches, then less place holders needed
                index = 0
                for i in range(len(text)):
                    #index and i are corresponding. a video and a text
                    while self.video_token in text[i]:#self.video_token = "<|video_pad|>" just to indicate this will later be embeddings
                        #replace the video_token with a placeholder, so that we can insert the video tokens later
                        # original grid for this video
                        t, h, w = video_grid_thw[index].tolist()
                        # compute how many temporal patches remain after compression
                        #  t = original #patches  →  target_frames = round(t*(1-compress_ratio))
                        # in our project, frame = patch, we are actually referring to patch
                        # target_frames = max(1, int(round(t * (1 - compress_ratio))))# this work well when compression ratio is 63/64.but at 7/8, it's ultimate result is different from modelling, because in modelling, there is per 10 frame compress, and here the rounding could mistach because round(sum) != sum(round)
                        target_frames = max(1, int(math.floor(t * (1 - compress_ratio))))
                        tokens_per_frame = h * w
                        num_placeholders = (target_frames * tokens_per_frame) // merge_length
                        print("num_placeholders:", num_placeholders)
                        
                        text[i] = text[i].replace(
                            self.video_token,
                            "<|placeholder|>" * num_placeholders,# in the meantime, replicate place_holder numbers to number of patches/merge length
                            1,
                        )
                        index += 1
                    text[i] = text[i].replace("<|placeholder|>", self.video_token)# replace the placeholder with video_token
            #here the text is tokenized. also <|video_pad|> will be replaced by certain number
            text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])# we can see what the specific number mean at tokenizer_config.json



            return BatchFeature(data={**text_inputs, **image_inputs, **videos_inputs})# text_inputs 包含input_ids(一个list，里面是206个token ids)，和attention_mask。videos_inputs 是完整的embedding tensor
        
        
        #####change stop here
        else:
            if video_grid_thw is not None:
                print("processing not compressing video")
                merge_length = self.image_processor.merge_size**2# if merge_size = 2, we need to merge 2x2 patches, then less place holders needed
                index = 0
                for i in range(len(text)):
                    while self.video_token in text[i]:#self.video_token = "<|video_pad|>" just to indicate this will later be embeddings
                        #replace the video_token with a placeholder, so that we can insert the video tokens later
                        text[i] = text[i].replace(
                            self.video_token,
                            "<|placeholder|>" * (video_grid_thw[index].prod() // merge_length),# in the meantime, replicate place_holder numbers to number of patches/merge length
                            1,
                        )
                        index += 1
                    text[i] = text[i].replace("<|placeholder|>", self.video_token)# replace the placeholder with video_token
            #here the text is tokenized. also <|video_pad|> will be replaced by certain number
            text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])# we can see what the specific number mean at tokenizer_config.json

            return BatchFeature(data={**text_inputs, **image_inputs, **videos_inputs})

    def batch_decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to Qwen2TokenizerFast's [`~PreTrainedTokenizer.batch_decode`]. Please
        refer to the docstring of this method for more information.
        """
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to Qwen2TokenizerFast's [`~PreTrainedTokenizer.decode`]. Please refer to
        the docstring of this method for more information.
        """
        return self.tokenizer.decode(*args, **kwargs)

    def post_process_image_text_to_text(self, generated_outputs):
        """
        Post-process the output of the model to decode the text.

        Args:
            generated_outputs (`torch.Tensor` or `np.ndarray`):
                The output of the model `generate` function. The output is expected to be a tensor of shape `(batch_size, sequence_length)`
                or `(sequence_length,)`.

        Returns:
            `List[str]`: The decoded text.
        """
        return self.tokenizer.batch_decode(
            generated_outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        image_processor_input_names = self.image_processor.model_input_names
        return list(dict.fromkeys(tokenizer_input_names + image_processor_input_names))


__all__ = ["Qwen2_5_VLProcessor"]
