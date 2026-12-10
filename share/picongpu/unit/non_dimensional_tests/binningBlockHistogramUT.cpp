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

#include <pmacc/boost_workaround.hpp>

#include "picongpu/plugins/binning/BlockHistogram.hpp"

#include <pmacc/math/operation/Add.hpp>
#include <pmacc/math/operation/Min.hpp>
#include <pmacc/math/operation/Sub.hpp>
#include <pmacc/memory/buffers/HostDeviceBuffer.hpp>
#include <pmacc/test/PMaccFixture.hpp>

#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace
{
    namespace binning = picongpu::plugins::binning::detail;
    namespace op = pmacc::math::operation;

    pmacc::test::PMaccFixture3D fixture;
    constexpr int itemsPerSuperCell = 64;
    constexpr int gridX = 7;
    constexpr int gridY = 5;

    HDINLINE int binForItem(int superCell, int item, int numBins)
    {
        // Heavily contended first bin, sprinkled with other bins. Keep the final bin untouched.
        return item % 2 == 0 ? 0 : (item + superCell * itemsPerSuperCell) % (numBins - 1);
    }

    HDINLINE bool isEmpty(int superCell)
    {
        // The first iteration in one block is empty, but later iterations must still be processed.
        return superCell % 7 == 1;
    }

    template<typename T_ReductionOp, bool T_shared>
    struct TestHistogramKernel
    {
        DINLINE void operator()(auto const& worker, auto out, int numBins, pmacc::DataSpace<DIM2> const& mappedGrid)
            const
        {
            using AtomicOp = op::traits::AlpakaAtomicOp_t<T_ReductionOp>;
            using Value = typename decltype(out)::ValueType;
            binning::binSuperCells<T_ReductionOp, T_shared>(
                worker,
                out,
                numBins,
                mappedGrid,
                [&](auto const& mappedIdx, auto bins, auto hierarchy)
                {
                    auto const superCell = mappedIdx.x() + gridX * mappedIdx.y();
                    if(isEmpty(superCell))
                        return;
                    pmacc::lockstep::makeForEach<itemsPerSuperCell>(worker)(
                        [&](int item)
                        {
                            auto const bin = binForItem(superCell, item, numBins);
                            auto const value = static_cast<Value>(superCell + item + 1);
                            alpaka::atomicOp<AtomicOp>(worker.getAcc(), &bins[bin], value, hierarchy);
                        });
                });
        }
    };

    template<typename T, typename T_ReductionOp, bool T_shared = true>
    void checkHistogram(int numBins)
    {
        constexpr T initial = static_cast<T>(42);
        auto hist = pmacc::HostDeviceBuffer<T, DIM1>(pmacc::DataSpace<DIM1>{numBins});
        auto& device = hist.getDeviceBuffer();
        device.setValue(initial);
        auto const mappedGrid = pmacc::DataSpace<DIM2>{gridX, gridY};
        if constexpr(T_shared)
        {
            auto const kernel = TestHistogramKernel<T_ReductionOp, true>{};
            auto const bytes = binning::BlockHistogramLayout{numBins}.entries() * sizeof(T);
            PMACC_LOCKSTEP_KERNEL(kernel).template configSMem<itemsPerSuperCell>(
                pmacc::DataSpace<DIM2>{3, 1},
                bytes)(device.getDataBox(), numBins, mappedGrid);
        }
        else
        {
            binning::launchBinning<TestHistogramKernel, T_ReductionOp>(
                mappedGrid,
                numBins,
                pmacc::math::CT::UInt32<itemsPerSuperCell>{},
                device.getDataBox());
        }
        hist.deviceToHost();

        std::vector<T> reference(numBins, initial);
        for(int superCell = 0; superCell < gridX * gridY; ++superCell)
        {
            if(isEmpty(superCell))
                continue;
            for(int item = 0; item < itemsPerSuperCell; ++item)
                T_ReductionOp{}(reference[binForItem(superCell, item, numBins)], static_cast<T>(superCell + item + 1));
        }
        auto const* result = hist.getHostBuffer().data();
        for(int bin = 0; bin < numBins; ++bin)
        {
            CAPTURE(bin);
            CHECK(result[bin] == reference[bin]);
        }
    }
} // namespace

TEST_CASE("persistent binning merges shared histograms and retains existing global bins", "[binning]")
{
    checkHistogram<double, op::Add>(26);
    checkHistogram<float, op::Add>(869);
    checkHistogram<int, op::Min>(26);
    checkHistogram<float, op::Add, false>(4097);
}

TEST_CASE("block histogram policy limits dynamic shared memory and only regroups suitable operations", "[binning]")
{
    using binning::BlockHistogramLayout;
    STATIC_CHECK(BlockHistogramLayout{26}.entries() == 8u * 27u);
    STATIC_CHECK(BlockHistogramLayout{869}.entries() == 869u);
    STATIC_CHECK(BlockHistogramLayout{4096}.fits<float>(64u * 1024u));
    STATIC_CHECK_FALSE(BlockHistogramLayout{4097}.fits<float>(64u * 1024u));
    STATIC_CHECK_FALSE(BlockHistogramLayout{0}.fits<float>(64u * 1024u));
    STATIC_CHECK_FALSE(BlockHistogramLayout{869}.fits<double>(4096u));
    STATIC_CHECK_FALSE((binning::canPrivatizeHistogram<op::Sub, int>) );
    STATIC_CHECK_FALSE((binning::canPrivatizeHistogram<op::Min, float>) );
}
