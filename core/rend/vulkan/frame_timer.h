/*
	GPU time of the screen's command buffer for the F7 overlay (rend/perf_diag.h): a time stamp at
	its start and one at its end, read back 4 frames later without waiting.

	This file is part of Flycast.

    Flycast is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 2 of the License, or
    (at your option) any later version.

    Flycast is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/
#pragma once
#include "vulkan_context.h"
#include "rend/perf_diag.h"

class VulkanFrameTimer
{
public:
	// Right after the command buffer is begun
	void begin(vk::CommandBuffer cmd)
	{
		stamped = false;
		if (!perfdiag::shown)
			return;
		VulkanContext *context = VulkanContext::Instance();
		const vk::PhysicalDeviceLimits& limits = context->GetPhysicalDevice().getProperties().limits;
		if (!limits.timestampComputeAndGraphics)
			return;
		if (!pool)
		{
			pool = context->GetDevice().createQueryPoolUnique(vk::QueryPoolCreateInfo(vk::QueryPoolCreateFlags(),
					vk::QueryType::eTimestamp, Frames * 2));
			frame = 0;
		}
		// (frames in flight: 2, so the one of 4 frames ago is done, or was never ended)
		if (frame >= 4)
		{
			u64 t[2];
			if (context->GetDevice().getQueryPoolResults(*pool, ((frame - 4) % Frames) * 2, 2, sizeof(t), t, sizeof(u64),
					vk::QueryResultFlagBits::e64) == vk::Result::eSuccess && t[1] >= t[0])
				perfdiag::add(perfdiag::GpuScreen, (double)(t[1] - t[0]) * limits.timestampPeriod * 1e-6);
		}
		const u32 slot = (frame % Frames) * 2;
		cmd.resetQueryPool(*pool, slot, 2);
		cmd.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, *pool, slot);
		stamped = true;
	}

	// Right before the command buffer is ended
	void end(vk::CommandBuffer cmd)
	{
		if (!stamped)
			return;
		cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *pool, (frame % Frames) * 2 + 1);
		frame++;
		stamped = false;
	}

	void term()
	{
		pool.reset();
		frame = 0;
		stamped = false;
	}

private:
	static constexpr u32 Frames = 8;
	vk::UniqueQueryPool pool;
	u32 frame = 0;
	bool stamped = false;
};
