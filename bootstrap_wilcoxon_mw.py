pairs. {f'Statistically significant differences were found for: {", ".join(sig_w)}' if sig_w else 'No significant differences were found'}.
{f'Parameters showing higher values during the transition period: {tr_hi}.' if tr_hi else ''}
{f'Parameters showing higher values during the heatwave period: {hw_hi}.' if hw_hi else ''}
{f'No significant within-event change was detected for: {ns_w}.' if ns_w else ''}
These paired comparisons avoid the temporal window confounding inherent
in between-group comparisons, and confirm that the atmospheric state
during the CHW-HR transition period is systematically distinct from
conditions during the preceding heatwave."
""")

    print('='*72)
    print('These auto-filled texts must be manually reviewed before pasting into the manuscript.')
    print('='*72)


def run_all(force_recompute: bool = False):
    SEP = '=' * 72
    print(SEP)
    print('BOOTSTRAP SENSITIVITY + PAIRED WILCOXON ANALYSIS')
    print('CHW-HR Paper - Sample Size Imbalance & Window Mismatch Tests')
    print(SEP)

    if not force_recompute:
        cached = load_bootstrap_cache()
        if cached is not None:
            boot_results, wilcox_results, avail = cached
            print(f'\n  Cache found - skipping computation.')
            print(f'  Recompute with: run_all(force_recompute=True)')
        else:
            print(f'\n  No cache found -> computing from main PKL ...')
            cached = None
    else:
        print(f'\n  force_recompute=True -> recomputing ...')
        cached = None

    if cached is None:
        chw_hw, non_hw, chw_tr, avail = load_data()
        boot_results   = run_bootstrap(chw_hw, non_hw, avail)
        wilcox_results = run_paired_wilcoxon(chw_hw, chw_tr, avail)
        save_bootstrap_cache(boot_results, wilcox_results, avail)

    boot_df, wilcox_df = build_summary_tables(boot_results, wilcox_results)

    print('\n-- Generating Figures --')
    if boot_results:
        plot_bootstrap_distributions(boot_results)
        plot_bootstrap_effect_sizes(boot_results)
    if wilcox_results:
        plot_paired_wilcoxon(wilcox_results)

    generate_reviewer_text(boot_df, wilcox_df)

    print(f'\n{SEP}')
    print(f'COMPLETE -> {OUT_DIR}')
    print(f'  bootstrap_cache.pkl')
    print(f'  bootstrap_sensitivity_results.csv')
    print(f'  paired_wilcoxon_results.csv')
    print(f'  Fig_Bootstrap_pvalue_distributions.png')
    print(f'  Fig_Bootstrap_effect_sizes.png')
    print(f'  Fig_Paired_Wilcoxon.png')
    print(SEP)


if __name__ == '__main__':
    run_all()