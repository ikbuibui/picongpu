/* Copyright 2023-2024 Tapish Narwal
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

#include "picongpu/plugins/binning/UnitConversion.hpp"
#include "picongpu/plugins/binning/axis/Axis.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace picongpu
{
    namespace plugins::binning
    {
        namespace axis
        {
            /**
             * Linear axis with contiguous fixed sized bins.
             * Axis splitting is defined with min, max and n_bins. Bin size = (max-min)/n_bins.
             * Bins are closed open [) intervals [min, min + size), [min + size, min + 2*size) ,..., [max-size, max).
             * Allocates 2 extra bins, for under and overflow. These are bin index 0 and (n_bins+2)-1
             * T_Attribute is a Numeric/Arithmetic type
             */
            template<typename T_Attribute, typename T_AttrFunctor>
            class LinearAxis
            {
            private:
                // Depends on other class members being initialized
                void initBinEdges()
                {
                    // user_nBins+1 edges
                    binEdges.reserve(axisSplit.nBins + 1);
                    auto const min = static_cast<double>(axisSplit.m_range.min);
                    auto const max = static_cast<double>(axisSplit.m_range.max);
                    for(size_t i = 0; i <= axisSplit.nBins; i++)
                        binEdges.emplace_back(std::lerp(min, max, static_cast<double>(i) / axisSplit.nBins));
                }

            public:
                struct LinearAxisKernel
                {
                    /** Function to place particle on axis, returns same type as min and max */
                    T_AttrFunctor getAttributeValue;
                    /**
                     * Min and max values in the range of the binning. Values outside this range are
                     * placed in overflow bins
                     * Range in PIC units
                     */
                    Range<T_Attribute> picRange;
                    uint32_t regularBins;
                    bool overflowEnabled;

                    struct FloatingBinning
                    {
                        T_Attribute scale;
                        T_Attribute cutoff;
                    };

                    struct IntegerBinning
                    {
                        uint64_t span;
                        uint64_t maxDiffWithProduct;
                    };

                    using Binning
                        = std::conditional_t<std::is_integral_v<T_Attribute>, IntegerBinning, FloatingBinning>;
                    Binning binning;

                    static Binning makeBinning(Range<T_Attribute> const& range, uint32_t bins)
                    {
                        if constexpr(std::is_integral_v<T_Attribute>)
                            return {
                                static_cast<uint64_t>(range.max) - static_cast<uint64_t>(range.min),
                                std::numeric_limits<uint64_t>::max() / bins};
                        else
                        {
                            auto const span = static_cast<double>(range.max) - range.min;
                            auto const scale = static_cast<double>(bins) / span;
                            if(!std::isfinite(range.min) || !std::isfinite(range.max)
                               || span > std::numeric_limits<T_Attribute>::max()
                               || scale > std::numeric_limits<T_Attribute>::max())
                                throw std::domain_error(
                                    "Linear axis range or scale is not representable in PIC units");
                            return {static_cast<T_Attribute>(scale), detail::regularBinCutoff<T_Attribute>(bins)};
                        }
                    }

                    LinearAxisKernel(
                        T_AttrFunctor const& attrFunc,
                        AxisSplitting<T_Attribute> const& axisSplit,
                        std::array<double, numUnits> const& unitsArr)
                        : getAttributeValue{attrFunc}
                        , picRange{toPICUnits(axisSplit.m_range.min, unitsArr), toPICUnits(axisSplit.m_range.max, unitsArr)}
                        , regularBins{axisSplit.nBins}
                        , overflowEnabled{axisSplit.enableOverflowBins}
                        , binning{makeBinning(picRange, regularBins)}
                    {
                    }

                    // Exact floor(diff * regularBins / span) for large 64-bit spans, without
                    // a 128-bit product on the device. Here 0 <= diff < span.
                    HDINLINE uint32_t wideIntegerBin(uint64_t diff) const
                    {
                        uint64_t remainder = 0;
                        uint32_t quotient = 0;
                        auto const span = binning.span;
                        for(int bit = 31; bit >= 0; --bit)
                        {
                            quotient <<= 1;
                            // Double the partial product, reducing the remainder before it can wrap.
                            if(remainder >= span - remainder)
                            {
                                remainder -= span - remainder;
                                ++quotient;
                            }
                            else
                                remainder += remainder;

                            if((regularBins >> bit) & 1u)
                            {
                                if(remainder >= span - diff)
                                {
                                    remainder -= span - diff;
                                    ++quotient;
                                }
                                else
                                    remainder += diff;
                            }
                        }
                        return quotient;
                    }

                    template<typename... Args>
                    ALPAKA_FN_HOST_ACC std::pair<bool, uint32_t> getBinIdx(Args const&... args) const
                    {
                        auto val = getAttributeValue(args...);

                        static_assert(
                            std::is_same<decltype(val), T_Attribute>::value,
                            "The return type of the axisAttributeFunctor should be the same as the type of Axis "
                            "min/max ");
                        if(!(val >= picRange.min && val < picRange.max))
                            return detail::outOfRangeBin(val, picRange, regularBins, overflowEnabled);

                        auto const offset = static_cast<uint32_t>(overflowEnabled);
                        if constexpr(std::is_integral_v<T_Attribute>)
                        {
                            // Unsigned subtraction represents the full nonnegative distance, even across zero.
                            auto const diff = static_cast<uint64_t>(val) - static_cast<uint64_t>(picRange.min);
                            if constexpr(sizeof(T_Attribute) == sizeof(uint64_t))
                            {
                                if(diff > binning.maxDiffWithProduct)
                                    return {true, wideIntegerBin(diff) + offset};
                            }
                            return {true, static_cast<uint32_t>((diff * regularBins) / binning.span) + offset};
                        }
                        else
                        {
                            auto const coordinate = (val - picRange.min) * binning.scale;
                            return {true, detail::regularBin(coordinate, binning.cutoff, regularBins) + offset};
                        }
                    }
                };

                using Type = T_Attribute;

                AxisSplitting<T_Attribute> axisSplit;
                /** Axis name, written out to OpenPMD */
                std::string label;
                /** Units(Dimensionality) of the axis */
                std::array<double, numUnits> units;
                LinearAxisKernel lAK;
                std::vector<double> binEdges;

                LinearAxis(
                    AxisSplitting<T_Attribute> const& axSplit,
                    T_AttrFunctor const& attrFunctor,
                    std::string const& label,
                    std::array<double, numUnits> const& units) // add type T_Attribute to the default label string
                    : axisSplit{axSplit}
                    , label{label}
                    , units{units}
                    , lAK{attrFunctor, axSplit, units}
                {
                    initBinEdges();
                }

                constexpr uint32_t getNBins() const
                {
                    return lAK.regularBins + (lAK.overflowEnabled ? 2u : 0u);
                }

                double getUnitConversion() const
                {
                    return getConversionFactor(units);
                }

                LinearAxisKernel getAxisKernel() const
                {
                    return lAK;
                }

                /**
                 * @return bin edges in SI units
                 */
                std::vector<double> getBinEdgesSI() const
                {
                    return binEdges;
                }
            };

            /**
             * @details Creates a linear axis Bin width is (max-min)/n_bins
             * @tparam T_Attribute Type of the deposition functor (This is also the type of min, max and return type of
             * the attrFunctor and if these types dont match this will throw an error)
             * @param axisSplitting
             * @param functorDescription
             */
            template<typename T_Attribute, typename T_FunctorDescription>
            HINLINE auto createLinear(
                AxisSplitting<T_Attribute> const& axSplit,
                T_FunctorDescription const& functorDesc)
            {
                static_assert(
                    std::is_same_v<typename T_FunctorDescription::QuantityType, T_Attribute>,
                    "Access functor return type and range type should be the same");
                /** this is doing an implicit conversion to T_attribute for min, max and scaling */
                return LinearAxis<T_Attribute, typename T_FunctorDescription::FunctorType>(
                    axSplit,
                    functorDesc.functor,
                    functorDesc.name,
                    functorDesc.units);
            }

        } // namespace axis
    } // namespace plugins::binning
} // namespace picongpu
