def plot_episode(dest, t, p, q, u, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(approach='#f4ce65', adsorption='#ed985e', transport='#72b6a1', release='#79aee3', unknown='#cccccc')
    fig, ax = plt.subplots(2, 1, figsize=(15, 6), sharex=True, gridspec_kw={'height_ratios': [4, 1]})
    ax[0].plot(t, p, color='#aaaaaa', lw=0.7, label='raw pressure')
    ax[0].plot(t, q, color='#202d3a', lw=1, label='filtered pressure')
    seen = set()
    for s in result['segments']:
        if s['start_time'] is None or s['end_time'] is None:
            continue
        phase = s['phase']
        ax[0].axvspan(s['start_time'], s['end_time'], color=colors[phase], alpha=0.3, label=phase if phase not in seen else None)
        seen.add(phase)
    ax[0].set_ylabel('fluid_pressure (raw units)')
    ax[0].legend(ncol=4, fontsize=8)
    ax[1].step(t, u, where='post')
    ax[1].set_ylabel('suction_on')
    ax[1].set_xlabel('episode time (s)')
    ax[1].set_yticks([0, 1])
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)
