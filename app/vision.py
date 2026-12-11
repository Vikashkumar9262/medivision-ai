from io import BytesIO
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE = 8 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 16_000_000

def prepare_image(raw: bytes) -> bytes:
    if not raw or len(raw) > MAX_IMAGE:
        raise ValueError('Choose a non-empty JPEG or PNG under 8 MB.')
    try:
        with Image.open(BytesIO(raw)) as img:
            if img.format not in {'JPEG','PNG'} or img.width * img.height > 16_000_000:
                raise ValueError('Only JPEG/PNG images up to 16 megapixels are supported.')
            img = ImageOps.exif_transpose(img).convert('RGB')
            img.thumbnail((1600,1600))
            out = BytesIO()
            img.save(out, format='JPEG', quality=90)
            return out.getvalue()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ValueError('Invalid or oversized image.') from e
