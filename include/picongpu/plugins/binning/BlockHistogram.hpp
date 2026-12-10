/* Copyright 2026 PIConGPU contributors
 *
 * This file is part of PIConGPU.
 *
 * PIConGPU is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * PIConGPU is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with PIConGPU.
 * If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include <pmacc/alpakaHelper/Device.hpp>
#include <pmacc/dimensions/DataSpace.hpp>
#include <pmacc/lockstep.hpp>
#include <pmacc/math/operation/traits.hpp>

#include <alpaka/acc/Traits.hpp>
#include <alpaka/atomic/Traits.hpp>
#include <alpaka/block/shared/dyn/Traits.hpp>
#include <alpaka/core/Positioning.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace picongpu::plugins::binning::detail
{
    struct BlockHistogramLayout
    {
        static constexpr int replicaCount = 8;
        static constexpr std::size_t sharedMemBudget = 16u * 1024u;

        int numBins;

        HDINLINE constexpr bool replicated() const
        {
            return numBins <= 32;
        }

        HDINLINE constexpr int pitch() const
        {
            // An odd stride puts replicas of a given bin in different banks, even for power-of-two bin counts.
            return replicated() ? (numBins | 1) : numBins;
        }

        HDINLINE constexpr std::size_t entries() const
        {
            return static_cast<std::size_t>(pitch()) * (replicated() ? replicaCount : 1);
        }

        template<typename T>
        HINLINE constexpr bool fits(std::size_t deviceLimit) const
        {
            return numBins > 0 && entries() <= std::min(deviceLimit, sharedMemBudget) / sizeof(T);
        }
    };

    template<typename T_Op, typename T>
    inline constexpr bool canPrivatizeHistogram = []
    {
        using AtomicOp = pmacc::math::operation::traits::AlpakaAtomicOp_t<T_Op>;
        constexpr bool integral = std::is_integral_v<T> && (sizeof(T) == 4u || sizeof(T) == 8u);
        // Regroup only operations known to support merging partial histograms. Keep floating min/max on the direct
        // path to avoid changing their handling of NaNs and signed zeros across backends.
        if constexpr(std::is_same_v<AtomicOp, alpaka::AtomicAdd>)
            return integral || std::is_same_v<T, float> || std::is_same_v<T, double>;
        else
            return integral
                   && (std::is_same_v<AtomicOp, alpaka::AtomicMin> || std::is_same_v<AtomicOp, alpaka::AtomicMax>
                       || std::is_same_v<AtomicOp, alpaka::AtomicAnd> || std::is_same_v<AtomicOp, alpaka::AtomicOr>
                       || std::is_same_v<AtomicOp, alpaka::AtomicXor>);
    }();

    template<typename T>
    struct SharedBins
    {
        using ValueType = T;
        T* bins;

        DINLINE T& operator[](int bin) const
        {
            return bins[bin];
        }
    };

    template<typename T_AtomicOp, typename T>
    DINLINE void mergeBin(T& dst, T src)
    {
        if constexpr(std::is_same_v<T_AtomicOp, alpaka::AtomicAdd> && std::is_integral_v<T>)
        {
            // Preserve integer atomic addition's wraparound in the register sum.
            using Unsigned = std::make_unsigned_t<T>;
            dst = static_cast<T>(static_cast<Unsigned>(dst) + static_cast<Unsigned>(src));
        }
        else
            T_AtomicOp{}(&dst, src);
    }

    /** Accumulate a subset of the mapper's grid in each block, or deposit directly for the original launch grid. */
    template<typename T_ReductionOp, bool T_shared, uint32_t T_dim>
    DINLINE void binSuperCells(
        auto const& worker,
        auto globalBins,
        int numBins,
        pmacc::DataSpace<T_dim> const& mappedGrid,
        auto const& accumulate)
    {
        if constexpr(T_shared)
        {
            using Value = typename decltype(globalBins)::ValueType;
            using AtomicOp = pmacc::math::operation::traits::AlpakaAtomicOp_t<T_ReductionOp>;
            constexpr auto neutral = pmacc::math::operation::traits::NeutralElement_v<T_ReductionOp, Value>;
            constexpr auto workers = std::remove_cvref_t<decltype(worker)>::numWorkers();
            auto const layout = BlockHistogramLayout{numBins};
            auto const pitch = layout.pitch();
            auto const& acc = worker.getAcc();
            auto* const shared = alpaka::getDynSharedMem<Value>(acc);
            auto const workerIdx = worker.workerIdx();
            auto const entries = static_cast<uint32_t>(layout.entries());
            for(auto i = workerIdx; i < entries; i += workers)
                shared[i] = neutral;
            worker.sync();

            auto const copy = layout.replicated() ? workerIdx % BlockHistogramLayout::replicaCount : 0u;
            auto const localBins = SharedBins<Value>{shared + copy * pitch};
            auto const mappedCount = static_cast<uint32_t>(mappedGrid.productOfComponents());
            // The persistent launch is linear, but accumulate receives the original logical mapper coordinate.
            auto const gridStride = static_cast<uint32_t>(worker.gridDomSizeND().x());
            for(auto i = static_cast<uint32_t>(worker.blockDomIdxND().x()); i < mappedCount; i += gridStride)
            {
                auto const mappedIdx = pmacc::DataSpace<T_dim>{pmacc::math::mapToND(mappedGrid, static_cast<int>(i))};
                accumulate(mappedIdx, localBins, alpaka::hierarchy::Threads{});
            }
            worker.sync();

            for(auto i = static_cast<int>(workerIdx); i < numBins; i += static_cast<int>(workers))
            {
                auto sum = shared[i];
                if(layout.replicated())
                {
#pragma unroll
                    for(int replica = 1; replica < BlockHistogramLayout::replicaCount; ++replica)
                        mergeBin<AtomicOp>(sum, shared[replica * pitch + i]);
                }
                if(sum != neutral)
                    alpaka::atomicOp<AtomicOp>(acc, &globalBins[i], sum, alpaka::hierarchy::Blocks{});
            }
        }
        else
            accumulate(worker.blockDomIdxND(), globalBins, alpaka::hierarchy::Blocks{});
    }

    template<uint32_t T_dim>
    HINLINE auto const& histogramDeviceProperties()
    {
        // PMacc selects one compute device for the lifetime of the rank.
        static auto const props
            = alpaka::getAccDevProps<pmacc::Acc<T_dim>>(pmacc::manager::Device<pmacc::ComputeDevice>::get().current());
        return props;
    }

    template<template<typename, bool> typename T_Kernel, typename T_ReductionOp, uint32_t T_dim, typename T_HistBox>
    HINLINE void launchBinning(
        pmacc::DataSpace<T_dim> const& mappedGrid,
        int numBins,
        auto const& blockConfig,
        T_HistBox globalBins,
        auto const&... args)
    {
#if (ALPAKA_ACC_GPU_CUDA_ENABLED || ALPAKA_ACC_GPU_HIP_ENABLED)
        using Value = typename T_HistBox::ValueType;
        if constexpr(canPrivatizeHistogram<T_ReductionOp, Value>)
        {
            auto const mappedCount = mappedGrid.productOfComponents();
            if(mappedCount == 0)
                return;
            auto const& props = histogramDeviceProperties<T_dim>();
            auto const layout = BlockHistogramLayout{numBins};
            if(layout.template fits<Value>(props.m_sharedMemSizeBytes) && props.m_multiProcessorCount > 0u)
            {
                // Keep the worker's dimensionality unchanged but cap the launch to four blocks per SM/CU.
                auto grid = pmacc::DataSpace<T_dim>::create(1);
                grid.x() = std::min(mappedCount, static_cast<int>(4u * props.m_multiProcessorCount));
                auto const kernel = T_Kernel<T_ReductionOp, true>{};
                PMACC_LOCKSTEP_KERNEL(kernel).configSMem(
                    grid,
                    blockConfig,
                    layout.entries() * sizeof(Value))(globalBins, args..., numBins, mappedGrid);
                return;
            }
        }
#endif
        auto const kernel = T_Kernel<T_ReductionOp, false>{};
        PMACC_LOCKSTEP_KERNEL(kernel).config(mappedGrid, blockConfig)(globalBins, args..., numBins, mappedGrid);
    }
} // namespace picongpu::plugins::binning::detail
