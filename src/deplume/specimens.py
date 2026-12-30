"""Built-in synthetic known-trajectory specimens for testing, benchmarking, and synthesis.

Includes:
1. ``thick_crosses_hairline``: thick pressure-swelled sweep crossing a fine hairline at steep & shallow angles
2. ``symmetric_ambiguous_crossing``: equal-width grazing/symmetric crossing for uncertainty calibration
3. ``elliptical_loop_train``: curved carrier spine with tapering elliptical loops
4. ``feather_plume_fan``: graded sweeping plume feathers crossing a hairline scroll
5. ``ornamental_bird_flourish``: substantial off-hand bird flourish combining sweeps, loop train, whorl, and plumes
6. ``dense_crosshatch_negative``: negative/stress-test case probing dense cross-hatched intersection limits
"""

from __future__ import annotations

from .schema import (
    CanvasSpec,
    CrossHatchRule,
    DeplumeDocument,
    FeatherFanRule,
    KnotSpec,
    LoopTrainRule,
    NestedWhorlRule,
    PenSpec,
    StrokeSpec,
    TerminalSpec,
    WidthSample,
)


def make_thick_crosses_hairline() -> DeplumeDocument:
    """Two clean crossings of a bold pressure-swelled sweep and a delicate hairline (steep + shallow)."""
    return DeplumeDocument(
        name="thick_crosses_hairline",
        description="Bold Spencerian pressure-swelled sweep crossing a fine 1.8px hairline at steep (~72 deg) and shallow (~28 deg) angles.",
        canvas=CanvasSpec(width=640, height=420),
        pens=[
            PenSpec(id="flex_bold", kind="pointed_flex", hairline_width=1.8, max_width=17.0, nib_angle_deg=-35.0, directional_strength=0.25),
            PenSpec(id="hairline", kind="pointed_flex", hairline_width=1.8, max_width=2.4, nib_angle_deg=-52.0, directional_strength=0.15),
        ],
        strokes=[
            StrokeSpec(
                id="thick_sweep",
                group="primary_sweep",
                pen_id="flex_bold",
                knots=[
                    KnotSpec(x=65, y=335, pressure=0.05),
                    KnotSpec(x=185, y=245, pressure=0.72),
                    KnotSpec(x=340, y=185, pressure=0.98),
                    KnotSpec(x=485, y=140, pressure=0.58),
                    KnotSpec(x=585, y=75, pressure=0.04),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.12),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.15),
                z_order=1,
            ),
            StrokeSpec(
                id="fine_hairline",
                group="counter_hairline",
                pen_id="hairline",
                knots=[
                    KnotSpec(x=120, y=72, pressure=0.10),
                    KnotSpec(x=245, y=215, pressure=0.12),
                    KnotSpec(x=355, y=315, pressure=0.10),
                    KnotSpec(x=475, y=215, pressure=0.12),
                    KnotSpec(x=555, y=62, pressure=0.08),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.08),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.08),
                z_order=2,
            ),
        ],
    )


def make_symmetric_ambiguous_crossing() -> DeplumeDocument:
    """Two equal-width curves meeting at a shallow kissing/grazing angle where pairing is genuinely uncertain."""
    return DeplumeDocument(
        name="symmetric_ambiguous_crossing",
        description="Equal-width symmetric grazing curves whose opaque crossing admits competing pass-through vs bounce decompositions.",
        canvas=CanvasSpec(width=520, height=360),
        pens=[
            PenSpec(id="equal_pen", kind="variable_width"),
        ],
        strokes=[
            StrokeSpec(
                id="curve_upper",
                group="branch_a",
                pen_id="equal_pen",
                knots=[
                    KnotSpec(x=70, y=115, pressure=6.0),
                    KnotSpec(x=260, y=180, pressure=6.0),
                    KnotSpec(x=450, y=115, pressure=6.0),
                ],
                start_terminal=TerminalSpec(kind="round"),
                end_terminal=TerminalSpec(kind="round"),
            ),
            StrokeSpec(
                id="curve_lower",
                group="branch_b",
                pen_id="equal_pen",
                knots=[
                    KnotSpec(x=70, y=245, pressure=6.0),
                    KnotSpec(x=260, y=180, pressure=6.0),
                    KnotSpec(x=450, y=245, pressure=6.0),
                ],
                start_terminal=TerminalSpec(kind="round"),
                end_terminal=TerminalSpec(kind="round"),
            ),
        ],
    )


def make_elliptical_loop_train() -> DeplumeDocument:
    """Curved guide spine carrying 8 tapering elliptical loops with downstroke shading."""
    return DeplumeDocument(
        name="elliptical_loop_train",
        description="Curved wing-edge train of 8 tapering elliptical loops with pointed-pen downstroke shading.",
        canvas=CanvasSpec(width=760, height=400),
        pens=[
            PenSpec(id="spencer_nib", kind="pointed_flex", hairline_width=1.6, max_width=8.5, nib_angle_deg=-52.0, directional_strength=0.45),
        ],
        rules=[
            LoopTrainRule(
                id="wing_loops",
                group="wing_loops",
                pen_id="spencer_nib",
                carrier_knots=[
                    KnotSpec(x=95, y=285),
                    KnotSpec(x=285, y=185),
                    KnotSpec(x=495, y=125),
                    KnotSpec(x=675, y=115),
                ],
                loop_count=8,
                spacing=1.0,
                start_u=0.05,
                end_u=0.95,
                rx_start=34.0,
                rx_end=15.0,
                ry_start=19.0,
                ry_end=8.5,
                tilt_deg=-38.0,
                tilt_end_deg=-24.0,
                follow_tangent=True,
                continuous_coil=False,
                pressure=0.65,
                pressure_phase_deg=115.0,
            )
        ],
    )


def make_feather_plume_fan() -> DeplumeDocument:
    """Graded family of 6 sweeping pressure-modulated plume feathers crossed by a fine hairline scroll."""
    return DeplumeDocument(
        name="feather_plume_fan",
        description="Six graded pressure-swelled plume feathers crossed by a continuous hairline counter-scroll.",
        canvas=CanvasSpec(width=740, height=440),
        pens=[
            PenSpec(id="plume_nib", kind="pointed_flex", hairline_width=1.5, max_width=12.5, nib_angle_deg=-42.0, directional_strength=0.35),
            PenSpec(id="hairline", kind="pointed_flex", hairline_width=1.7, max_width=2.2, nib_angle_deg=-52.0, directional_strength=0.1),
        ],
        strokes=[
            StrokeSpec(
                id="counter_scroll",
                group="scroll",
                pen_id="hairline",
                knots=[
                    KnotSpec(x=220, y=385, pressure=0.10),
                    KnotSpec(x=345, y=270, pressure=0.12),
                    KnotSpec(x=455, y=145, pressure=0.10),
                    KnotSpec(x=615, y=75, pressure=0.08),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.10),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.12),
                z_order=5,
            )
        ],
        rules=[
            FeatherFanRule(
                id="plume_fan",
                group="feathers",
                pen_id="plume_nib",
                anchor_knots=[
                    KnotSpec(x=105, y=175),
                    KnotSpec(x=155, y=245),
                    KnotSpec(x=235, y=305),
                ],
                count=6,
                spacing=1.0,
                length_start=235.0,
                length_end=350.0,
                angle_start_deg=-26.0,
                angle_end_deg=12.0,
                arch_start=-46.0,
                arch_end=-62.0,
                pressure=0.82,
                pressure_pos=0.40,
            )
        ],
    )


def make_ornamental_bird_flourish() -> DeplumeDocument:
    """Substantial, coherent off-hand Spencerian bird flourish composed of sweeps, loop train, whorl, and plumes."""
    return DeplumeDocument(
        name="ornamental_bird_flourish",
        description="Substantial off-hand ornamental bird flourish combining primary pointed-pen sweeps, curved wing elliptical loop train, nested breast whorl, fanning tail plumes, and counter-scroll hairlines.",
        canvas=CanvasSpec(width=960, height=640, background="#faf7f0", ink_color="#18161a"),
        pens=[
            PenSpec(id="master_quill", kind="pointed_flex", hairline_width=1.4, max_width=16.5, nib_angle_deg=-38.0, directional_strength=0.38),
            PenSpec(id="loop_quill", kind="pointed_flex", hairline_width=1.35, max_width=7.5, nib_angle_deg=-52.0, directional_strength=0.42),
            PenSpec(id="hairline_quill", kind="pointed_flex", hairline_width=1.35, max_width=3.2, nib_angle_deg=-52.0, directional_strength=0.22),
        ],
        strokes=[
            # 1. Grand upper wing canopy sweep (classic W.E. Dennis bold S-crest)
            StrokeSpec(
                id="wing_upper_canopy",
                group="wing_primary",
                pen_id="master_quill",
                knots=[
                    KnotSpec(x=485, y=285, pressure=0.06),
                    KnotSpec(x=575, y=180, pressure=0.68),
                    KnotSpec(x=705, y=155, pressure=0.98),
                    KnotSpec(x=815, y=132, pressure=0.48),
                    KnotSpec(x=885, y=74, pressure=0.02),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.14),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.18),
                z_order=4,
            ),
            # 2. Secondary parallel wing ridge sweep
            StrokeSpec(
                id="wing_secondary_ridge",
                group="wing_primary",
                pen_id="master_quill",
                knots=[
                    KnotSpec(x=475, y=325, pressure=0.04),
                    KnotSpec(x=590, y=235, pressure=0.58),
                    KnotSpec(x=725, y=200, pressure=0.82),
                    KnotSpec(x=845, y=148, pressure=0.32),
                    KnotSpec(x=910, y=96, pressure=0.02),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.14),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.18),
                z_order=4,
            ),
            # 3. Left sweeping crest / neck-to-crown flourish joining cleanly at beak tip
            StrokeSpec(
                id="head_crest_sweep",
                group="head_neck",
                pen_id="master_quill",
                knots=[
                    KnotSpec(x=284, y=268, pressure=0.05),
                    KnotSpec(x=348, y=236, pressure=0.66),
                    KnotSpec(x=420, y=224, pressure=0.44),
                    KnotSpec(x=492, y=192, pressure=0.04),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.14),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.22),
                z_order=5,
            ),
            # 4. Graceful swan S-neck and beak curve
            StrokeSpec(
                id="neck_beak_spine",
                group="head_neck",
                pen_id="hairline_quill",
                knots=[
                    KnotSpec(x=282, y=269, pressure=0.16),
                    KnotSpec(x=335, y=274, pressure=0.40),
                    KnotSpec(x=405, y=262, pressure=0.24),
                    KnotSpec(x=446, y=318, pressure=0.32),
                    KnotSpec(x=402, y=390, pressure=0.66),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.12),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.14),
                z_order=5,
            ),
            # 5. Lower beak line & eye accent
            StrokeSpec(
                id="beak_lower",
                group="head_neck",
                pen_id="hairline_quill",
                knots=[
                    KnotSpec(x=286, y=271, pressure=0.14),
                    KnotSpec(x=322, y=282, pressure=0.32),
                    KnotSpec(x=358, y=274, pressure=0.10),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.15),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.15),
                z_order=5,
            ),
            StrokeSpec(
                id="eye_ring",
                group="head_neck",
                pen_id="hairline_quill",
                knots=[
                    KnotSpec(x=362, y=252, pressure=0.72),
                    KnotSpec(x=370, y=256, pressure=0.42),
                    KnotSpec(x=362, y=260, pressure=0.62),
                    KnotSpec(x=354, y=256, pressure=0.42),
                ],
                closed=True,
                z_order=6,
            ),
            # 6. Grand basal S-scroll anchoring the whole bird composition
            StrokeSpec(
                id="base_scroll_main",
                group="base_scroll",
                pen_id="master_quill",
                knots=[
                    KnotSpec(x=98, y=514, pressure=0.04),
                    KnotSpec(x=225, y=458, pressure=0.66),
                    KnotSpec(x=415, y=468, pressure=0.92),
                    KnotSpec(x=595, y=432, pressure=0.42),
                    KnotSpec(x=755, y=486, pressure=0.06),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.15),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.18),
                z_order=3,
            ),
            # 7. Asymmetric Spencerian framing hairline sweeping around crest and crossing the upper wing
            StrokeSpec(
                id="framing_halo_hairline",
                group="base_scroll",
                pen_id="hairline_quill",
                knots=[
                    KnotSpec(x=130, y=485, pressure=0.06),
                    KnotSpec(x=176, y=282, pressure=0.16),
                    KnotSpec(x=342, y=126, pressure=0.20),
                    KnotSpec(x=558, y=104, pressure=0.14),
                    KnotSpec(x=706, y=178, pressure=0.06),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.10),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.14),
                z_order=1,
            ),
            # 8. Delicate lower counter-scroll crossing the thick basal sweep cleanly
            StrokeSpec(
                id="base_counter_hairline",
                group="base_scroll",
                pen_id="hairline_quill",
                knots=[
                    KnotSpec(x=245, y=545, pressure=0.05),
                    KnotSpec(x=395, y=518, pressure=0.18),
                    KnotSpec(x=530, y=456, pressure=0.12),
                    KnotSpec(x=640, y=528, pressure=0.20),
                    KnotSpec(x=520, y=572, pressure=0.05),
                ],
                start_terminal=TerminalSpec(kind="taper", taper_fraction=0.12),
                end_terminal=TerminalSpec(kind="taper", taper_fraction=0.12),
                z_order=1,
            ),
        ],
        rules=[
            # A. Nested oval whorl forming the bird's luminous breast
            NestedWhorlRule(
                id="breast_whorl",
                group="breast_whorl",
                pen_id="master_quill",
                cx=445.0,
                cy=382.0,
                count=4,
                rx_outer=118.0,
                ry_outer=66.0,
                scale_step=0.76,
                drift_x=10.0,
                drift_y=-4.0,
                rotation_deg=-10.0,
                pressure=0.68,
                pressure_angle_deg=110.0,
                continuous_spiral=False,
                z_order=2,
            ),
            # B. Curved wing elliptical loop train running beneath the bold wing sweep
            LoopTrainRule(
                id="wing_loop_train",
                group="wing_loops",
                pen_id="loop_quill",
                carrier_knots=[
                    KnotSpec(x=540, y=355),
                    KnotSpec(x=635, y=295),
                    KnotSpec(x=740, y=238),
                    KnotSpec(x=838, y=188),
                ],
                loop_count=8,
                spacing=1.0,
                start_u=0.04,
                end_u=0.96,
                rx_start=31.0,
                rx_end=13.0,
                ry_start=17.0,
                ry_end=7.5,
                tilt_deg=-42.0,
                tilt_end_deg=-26.0,
                follow_tangent=True,
                continuous_coil=False,
                pressure=0.62,
                pressure_phase_deg=120.0,
                z_order=3,
            ),
            # C. Sweeping fanning tail plumes extending gracefully to the left
            FeatherFanRule(
                id="tail_plume_fan",
                group="tail_plumes",
                pen_id="master_quill",
                anchor_knots=[
                    KnotSpec(x=345, y=342),
                    KnotSpec(x=322, y=385),
                    KnotSpec(x=312, y=428),
                ],
                count=6,
                spacing=1.0,
                length_start=195.0,
                length_end=265.0,
                angle_start_deg=198.0,
                angle_end_deg=164.0,
                arch_start=32.0,
                arch_end=48.0,
                pressure=0.72,
                pressure_pos=0.38,
                z_order=2,
            ),
            # D. Lower right trailing wing-tip plumes
            FeatherFanRule(
                id="wing_trailing_plumes",
                group="wing_plumes",
                pen_id="master_quill",
                anchor_knots=[
                    KnotSpec(x=565, y=380),
                    KnotSpec(x=572, y=408),
                    KnotSpec(x=566, y=436),
                ],
                count=5,
                spacing=1.0,
                length_start=230.0,
                length_end=175.0,
                angle_start_deg=-12.0,
                angle_end_deg=14.0,
                arch_start=-26.0,
                arch_end=-18.0,
                pressure=0.66,
                pressure_pos=0.44,
                z_order=2,
            ),
        ],
    )


def make_dense_crosshatch_negative() -> DeplumeDocument:
    """Negative/stress-test case: dense intersecting cross-hatched feather lattice."""
    return DeplumeDocument(
        name="dense_crosshatch_negative",
        description="Negative stress-test case: dense 10x10 curved cross-hatch lattice where crossing density exceeds clean monocular separation.",
        canvas=CanvasSpec(width=600, height=340),
        pens=[
            PenSpec(id="fine", kind="pointed_flex", hairline_width=1.6, max_width=4.2, nib_angle_deg=-45.0, directional_strength=0.2),
        ],
        rules=[
            CrossHatchRule(
                id="dense_lattice",
                group="hatch",
                pen_id="fine",
                carrier_knots=[
                    KnotSpec(x=85, y=220),
                    KnotSpec(x=300, y=150),
                    KnotSpec(x=515, y=195),
                ],
                count_a=12,
                count_b=12,
                angle_a_deg=44.0,
                angle_b_deg=-44.0,
                length=125.0,
                arch=14.0,
                pressure=0.35,
            )
        ],
    )


def make_self_crossing_continuous_coil() -> DeplumeDocument:
    """Single-pen self-crossing continuous trochoidal coil along a curved carrier spine."""
    from .schema import ContinuousCoilRule

    return DeplumeDocument(
        name="self_crossing_continuous_coil",
        description="Single-pen self-crossing continuous calligraphic coil (6 overlapping elliptical turns) with phase-locked downstroke shading.",
        canvas=CanvasSpec(width=760, height=380),
        pens=[
            PenSpec(id="coil_quill", kind="pointed_flex", hairline_width=1.8, max_width=7.2, nib_angle_deg=-52.0, directional_strength=0.45),
        ],
        rules=[
            ContinuousCoilRule(
                id="continuous_coil_0",
                group="coil",
                pen_id="coil_quill",
                carrier_knots=[
                    KnotSpec(x=95, y=245),
                    KnotSpec(x=310, y=165),
                    KnotSpec(x=520, y=145),
                    KnotSpec(x=670, y=170),
                ],
                turns=6.0,
                phase_start_deg=20.0,
                direction=1,
                spacing=1.0,
                start_u=0.05,
                end_u=0.95,
                rx_start=46.0,
                rx_end=28.0,
                ry_start=34.0,
                ry_end=20.0,
                tilt_deg=-18.0,
                follow_tangent=True,
                pressure=0.68,
                pressure_phase_deg=115.0,
            )
        ],
    )


def make_broad_nib_asymmetric_crossing() -> DeplumeDocument:
    """Broad-nib asymmetric italic strokes with strong directional thick/thin contrast crossing cleanly."""
    return DeplumeDocument(
        name="broad_nib_asymmetric_crossing",
        description="Broad-nib calligraphy strokes with asymmetric left/right support and 4:1 directional contrast crossing at ~65 deg.",
        canvas=CanvasSpec(width=520, height=360),
        pens=[
            PenSpec(id="chancery_nib", kind="broad_nib", vertical_width=13.5, contrast=0.22, nib_angle_deg=-35.0),
            PenSpec(id="asym_var", kind="variable_width"),
        ],
        strokes=[
            StrokeSpec(
                id="broad_arch",
                group="broad",
                pen_id="chancery_nib",
                knots=[
                    KnotSpec(x=65, y=275),
                    KnotSpec(x=165, y=130),
                    KnotSpec(x=315, y=105),
                    KnotSpec(x=445, y=245),
                ],
                start_terminal=TerminalSpec(kind="flat"),
                end_terminal=TerminalSpec(kind="flat"),
            ),
            StrokeSpec(
                id="asym_sweep",
                group="broad",
                pen_id="asym_var",
                knots=[
                    KnotSpec(x=70, y=125),
                    KnotSpec(x=245, y=195),
                    KnotSpec(x=445, y=145),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=1.2, wr=0.8),
                    WidthSample(u=0.45, wl=7.8, wr=2.1),
                    WidthSample(u=0.75, wl=6.2, wr=1.8),
                    WidthSample(u=1.0, wl=1.0, wr=0.7),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
        ],
    )


def make_parallel_hairlines_crossing() -> DeplumeDocument:
    """Three closely spaced parallel fine hairlines (~6 px center spacing) crossing a bold shaded sweep."""
    return DeplumeDocument(
        name="parallel_hairlines_crossing",
        description="Three closely spaced parallel fine hairlines crossing a bold variable-width shaded sweep.",
        canvas=CanvasSpec(width=520, height=360),
        pens=[PenSpec(id="var", kind="variable_width")],
        strokes=[
            StrokeSpec(
                id="bold_diagonal",
                group="thick",
                pen_id="var",
                knots=[
                    KnotSpec(x=125, y=45),
                    KnotSpec(x=245, y=180),
                    KnotSpec(x=375, y=315),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=1.2, wr=1.2),
                    WidthSample(u=0.5, wl=6.8, wr=6.8),
                    WidthSample(u=1.0, wl=1.2, wr=1.2),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            *[
                StrokeSpec(
                    id=f"hairline_{idx}",
                    group="hairline",
                    pen_id="var",
                    knots=[
                        KnotSpec(x=60, y=195 + dy),
                        KnotSpec(x=250, y=162 + dy),
                        KnotSpec(x=455, y=130 + dy),
                    ],
                    width_profile=[
                        WidthSample(u=0.0, wl=0.85, wr=0.85),
                        WidthSample(u=0.5, wl=1.05, wr=1.05),
                        WidthSample(u=1.0, wl=0.85, wr=0.85),
                    ],
                    start_terminal=TerminalSpec(kind="taper"),
                    end_terminal=TerminalSpec(kind="taper"),
                )
                for idx, dy in enumerate((-12.0, 0.0, 12.0))
            ],
        ],
    )


def make_abrupt_cusp_and_crossing() -> DeplumeDocument:
    """Calligraphic V-cusp stroke with a legitimate sharp corner crossed by an ornamental hairline sweep."""
    return DeplumeDocument(
        name="abrupt_cusp_and_crossing",
        description="Sharp calligraphic V-cusp stroke (legitimate point_type='corner') crossed by a continuous sweeping hairline.",
        canvas=CanvasSpec(width=500, height=360),
        pens=[PenSpec(id="var", kind="variable_width")],
        strokes=[
            StrokeSpec(
                id="cusp_v",
                group="lettering",
                pen_id="var",
                knots=[
                    KnotSpec(x=95, y=70, pressure=2.2),
                    KnotSpec(x=155, y=180, pressure=6.4),
                    KnotSpec(x=235, y=285, pressure=2.4, point_type="corner"),
                    KnotSpec(x=320, y=175, pressure=2.6),
                    KnotSpec(x=395, y=75, pressure=2.0),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=1.2, wr=1.2),
                    WidthSample(u=0.25, wl=3.4, wr=3.4),
                    WidthSample(u=0.50, wl=1.5, wr=1.5),
                    WidthSample(u=0.75, wl=1.6, wr=1.6),
                    WidthSample(u=1.0, wl=1.0, wr=1.0),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            StrokeSpec(
                id="crossing_sweep",
                group="flourish",
                pen_id="var",
                knots=[
                    KnotSpec(x=55, y=215),
                    KnotSpec(x=245, y=178),
                    KnotSpec(x=445, y=195),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=0.9, wr=0.9),
                    WidthSample(u=0.5, wl=2.1, wr=2.1),
                    WidthSample(u=1.0, wl=0.9, wr=0.9),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
        ],
    )


def make_unequal_widths_grazing() -> DeplumeDocument:
    """Extreme 14:1 bold shaded sweep crossing a fine hairline plus a shallow grazing contact."""
    return DeplumeDocument(
        name="unequal_widths_grazing",
        description="14:1 bold shaded sweep crossing a 1.4 px hairline and grazing a secondary medium arc at ~18 deg.",
        canvas=CanvasSpec(width=540, height=360),
        pens=[PenSpec(id="var", kind="variable_width")],
        strokes=[
            StrokeSpec(
                id="bold_shade",
                group="thick",
                pen_id="var",
                knots=[
                    KnotSpec(x=65, y=255),
                    KnotSpec(x=265, y=180),
                    KnotSpec(x=475, y=115),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=1.0, wr=1.0),
                    WidthSample(u=0.48, wl=9.2, wr=9.2),
                    WidthSample(u=0.72, wl=7.0, wr=7.0),
                    WidthSample(u=1.0, wl=1.0, wr=1.0),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            StrokeSpec(
                id="fine_cross",
                group="hairline",
                pen_id="var",
                knots=[
                    KnotSpec(x=135, y=65),
                    KnotSpec(x=245, y=190),
                    KnotSpec(x=345, y=315),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=0.7, wr=0.7),
                    WidthSample(u=0.5, wl=0.75, wr=0.75),
                    WidthSample(u=1.0, wl=0.7, wr=0.7),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            StrokeSpec(
                id="grazing_arc",
                group="medium",
                pen_id="var",
                knots=[
                    KnotSpec(x=120, y=150),
                    KnotSpec(x=295, y=166),
                    KnotSpec(x=470, y=220),
                ],
                width_profile=[
                    WidthSample(u=0.0, wl=1.1, wr=1.1),
                    WidthSample(u=0.5, wl=2.0, wr=2.0),
                    WidthSample(u=1.0, wl=1.1, wr=1.1),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
        ],
    )


def make_continuous_crossing_curves() -> DeplumeDocument:
    """Three sweeping variable-width S/C curves intersecting in a clean 3-crossing triangle."""
    return DeplumeDocument(
        name="continuous_crossing_curves",
        description="Three continuous variable-width calligraphic sweeps intersecting in three well-separated crossings.",
        canvas=CanvasSpec(width=540, height=380),
        pens=[
            PenSpec(id="flex", kind="pointed_flex", hairline_width=1.8, max_width=11.0, nib_angle_deg=-48.0, directional_strength=0.45),
        ],
        strokes=[
            StrokeSpec(
                id="sweep_upper",
                group="flourish",
                pen_id="flex",
                knots=[
                    KnotSpec(x=55, y=140, pressure=0.15),
                    KnotSpec(x=265, y=115, pressure=0.75),
                    KnotSpec(x=485, y=165, pressure=0.15),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            StrokeSpec(
                id="sweep_diag_lr",
                group="flourish",
                pen_id="flex",
                knots=[
                    KnotSpec(x=105, y=55, pressure=0.15),
                    KnotSpec(x=235, y=205, pressure=0.88),
                    KnotSpec(x=465, y=295, pressure=0.15),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
            StrokeSpec(
                id="sweep_diag_rl",
                group="flourish",
                pen_id="flex",
                knots=[
                    KnotSpec(x=420, y=55, pressure=0.15),
                    KnotSpec(x=295, y=195, pressure=0.62),
                    KnotSpec(x=90, y=315, pressure=0.15),
                ],
                start_terminal=TerminalSpec(kind="taper"),
                end_terminal=TerminalSpec(kind="taper"),
            ),
        ],
    )


SPECIMEN_BUILDERS = {
    "thick_crosses_hairline": make_thick_crosses_hairline,
    "symmetric_ambiguous_crossing": make_symmetric_ambiguous_crossing,
    "elliptical_loop_train": make_elliptical_loop_train,
    "self_crossing_continuous_coil": make_self_crossing_continuous_coil,
    "feather_plume_fan": make_feather_plume_fan,
    "ornamental_bird_flourish": make_ornamental_bird_flourish,
    "dense_crosshatch_negative": make_dense_crosshatch_negative,
    "continuous_crossing_curves": make_continuous_crossing_curves,
    "broad_nib_asymmetric_crossing": make_broad_nib_asymmetric_crossing,
    "parallel_hairlines_crossing": make_parallel_hairlines_crossing,
    "abrupt_cusp_and_crossing": make_abrupt_cusp_and_crossing,
    "unequal_widths_grazing": make_unequal_widths_grazing,
}


def build_specimen(name: str) -> DeplumeDocument:
    if name not in SPECIMEN_BUILDERS:
        raise KeyError(f"Unknown specimen '{name}'. Available: {', '.join(sorted(SPECIMEN_BUILDERS))}")
    return SPECIMEN_BUILDERS[name]()
