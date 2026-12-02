// High FPS mode: renders extra frames between two consecutive game frames by
// interpolating the screen-space vertex positions of matching TA strips.
// Game logic, input and audio keep running at the game's own 60 Hz.
#pragma once
#include "ta_ctx.h"

namespace frameinterp
{
// Called by the TA parser for each render pass, before the vertex index is built,
// to record the strips (vertex ranges) of the context being parsed.
void captureStrips(const rend_context& ctx, const RenderPass& previousPass, const RenderPass& pass);

// Called after a to-screen context has been parsed. Matches it with the previous frame
// and keeps it as the reference for the next one.
// Returns the number of in-between frames to render before this one.
int prepare(rend_context& ctx);

// Computes the vertices of in-between frame number index (0 is the closest to the previous frame).
void buildFrame(const rend_context& ctx, int index);

// Swap the in-between vertices with the context ones (call twice to restore).
void swapVertices(rend_context& ctx);

// Frames shown for the current game frame: the vsync swap interval is divided by it.
int presentDivisor();

// Called once in-between frame number index is presented, with the time its rendering took
// and the time including the presentation. Without vsync, waits until it is time to present the next frame.
void inBetweenPresented(int index, double renderSeconds, double totalSeconds);

// Called after the real frame is rendered, with the time its rendering took.
void realFrameRendered(double renderSeconds);

// Number of in-between frames presented so far (for the FPS counter)
u32 inBetweenFrames();
}
