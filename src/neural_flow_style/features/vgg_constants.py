"""Official checkpoint identities and LNST feature settings; no ML imports."""
MEAN = (.485 * 255, .456 * 255, .406 * 255)
BLOCKS = (2, 2, 4, 4, 4)
LAYERS = tuple(f'conv{block}_{layer}' for block, count in enumerate(BLOCKS, 1) for layer in range(1, count + 1))
CHECKPOINT_SHA256 = '9c015f6bb30909a70c0d2731c07e517d102eeb3f6ee5f902ad498b825661a1c1'
ARCHIVE_SHA256 = '9071fd96f91e261c62378cd073897cf038a278a1fbd6c763a8f9eecf311a3cf8'
URL = 'https://storage.googleapis.com/download.tensorflow.org/models/vgg_19_2016_08_28.tar.gz'
