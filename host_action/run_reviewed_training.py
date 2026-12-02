"""File-based entry point required by Python 3.14 forkserver data workers."""
def main():
    import train_merged_rgb as rgb
    rgb.OUT=rgb.BASE/'data/prepared/reviewed_actions_20261017'
    rgb.RUN=rgb.BASE/'data/runs/reviewed_rgb_20261017'
    if not (rgb.RUN/'metrics.json').exists():rgb.main()
    import train_merged_temporal as t
    t.OUT=t.BASE/'data/prepared/reviewed_actions_20261017'
    t.RUN=t.BASE/'data/runs/reviewed_temporal_20261017'
    if not (t.RUN/'metrics.json').exists():t.main()


if __name__=='__main__':main()
