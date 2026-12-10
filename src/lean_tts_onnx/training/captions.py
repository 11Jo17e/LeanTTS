from .latent_data import LatentShardDataset


def plain_transcript(caption):
    for prefix, suffix in (('A person says, "', '"'), ('一人说：“', '”')):
        if caption.startswith(prefix) and caption.endswith(suffix):
            return caption[len(prefix):-len(suffix)].strip()
    return caption.strip()


class TranscriptDataset(LatentShardDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        item['caption'] = plain_transcript(item['caption'])
        return item
