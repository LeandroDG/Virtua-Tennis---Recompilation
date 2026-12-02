// 120 fps mode: renders an extra frame between two consecutive game frames by
// interpolating the screen-space vertex positions of matching TA strips.
// Game logic, input and audio keep running at the game's own 60 Hz.
#pragma once
#include "ta_ctx.h"

namespace frameinterp
{
// Called by the TA parser for each render pass, before the vertex index is built,
// to record the strips (vertex ranges) of the context being parsed.
void captureStrips(const rend_context& ctx, const RenderPass& previousPass, const RenderPass& pass);

// Called after a to-screen context has been parsed. Builds the in-between frame and
// keeps this frame as the reference for the next one.
// Returns true if an in-between frame should be rendered before this one.
bool prepare(rend_context& ctx);

// Swap the in-between vertices with the context ones (call twice to restore).
void swapVertices(rend_context& ctx);

// Value the swap interval is divided by when presenting (2 while interpolating).
int presentDivisor();

// Called once the in-between frame is presented. Without vsync, waits until it is time
// to present the real frame.
void inBetweenPresented(double renderSeconds);

// Number of in-between frames presented so far (for the FPS counter)
u32 inBetweenFrames();
}
