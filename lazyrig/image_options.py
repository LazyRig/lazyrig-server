"""Validate the image options exposed by LazyRig before loading a worker."""
import math
from .image_sizes import image_architecture, is_qwen_image_21

NATIVE_OPTIONS = ('negative_prompt', 'guidance_scale', 'max_sequence_length')
IMAGE_INTEGER_LIMITS = {'steps': (1, 100), 'seed': (-1, 2147483647)}


def image_integer(field, value):
    low, high = IMAGE_INTEGER_LIMITS[field]
    if type(value) in (int, float, str):
        try:
            number = int(value)
        except (OverflowError, ValueError):
            pass
        else:
            if (type(value) is not float or number == value) and low <= number <= high:
                return number
    raise ValueError(f'{field} must be an integer from {low} to {high}')


def compatible_defaults(model):
    values = model.get('generation', {})
    # Older versions let users save a negative prompt for any image model.
    if 'negative_prompt' in values and image_architecture(model) == 'Flux2KleinPipeline':
        return {key: value for key, value in values.items() if key != 'negative_prompt'}
    return values


def validate_options(model, values, *, check_export=True):
    if 'guidance_scale' in values:
        value = values['guidance_scale']
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError('guidance_scale must be a finite number from 0 to 100')
    if 'negative_prompt' in values:
        if check_export and image_architecture(model) == 'Flux2KleinPipeline':
            raise ValueError('FLUX.2 [klein] does not accept a negative_prompt in OpenVINO GenAI')
        if not isinstance(values['negative_prompt'], str):
            raise ValueError('negative_prompt must be a string')
        if values.get('guidance_scale', 4 if is_qwen_image_21(model) else 7.5) <= 1:
            raise ValueError('negative_prompt requires guidance_scale greater than 1 in OpenVINO; disable the negative prompt or increase guidance')
    if 'max_sequence_length' in values:
        if check_export and not is_qwen_image_21(model):
            raise ValueError('LazyRig currently exposes max_sequence_length for Qwen-Image-2.1 only')
        value = values['max_sequence_length']
        if type(value) is not int or not 1 <= value <= 1048576:
            raise ValueError('max_sequence_length must be an integer from 1 to 1048576')
