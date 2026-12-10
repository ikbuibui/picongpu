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
                        using DiffType
                            = std::conditional_t<(sizeof(T_Attribute) <= sizeof(uint32_t)), uint32_t, uint64_t>;

                        uint64_t fractionLow;
                        uint64_t fractionHigh; // Nonzero only when the fraction uses two words.
                        uint32_t whole;

                        // Append 64 binary fractional digits of remainder / span, carrying the
                        // remainder to the next word. The doubling cannot wrap.
                        static uint64_t fractionWord(uint64_t& remainder, uint64_t span)
                        {
                            uint64_t word = 0;
                            for(unsigned bit = 0; bit < 64; ++bit)
                            {
                                auto const gap = span - remainder;
                                auto const carry = remainder >= gap;
                                remainder = carry ? remainder - gap : remainder + remainder;
                                word = (word << 1) | static_cast<uint64_t>(carry);
                            }
                            return word;
                        }

                        static IntegerBinning make(uint64_t span, uint32_t bins)
                        {
                            auto const whole = static_cast<uint32_t>(bins / span);
                            auto remainder = bins % span;
                            if(remainder == 0)
                                return {0, 0, whole};

                            // Round the fractional part of bins / span up to p bits. Since
                            // diff < span and 2^p >= span^2, this adds less than 1 / span to the
                            // product. The exact product is a multiple of 1 / span, so its floor is unchanged.
                            uint64_t high = 0;
                            if(span > (uint64_t{1} << 32))
                                high = fractionWord(remainder, span); // p = 128; bins < span, so whole = 0.
                            auto low = fractionWord(remainder, span); // p = 64 for spans up to 2^32.
                            if(remainder != 0 && ++low == 0)
                                ++high;
                            return {low, high, whole};
                        }

                        HDINLINE static uint64_t multiplyHigh(uint64_t a, uint64_t b)
                        {
#if PMACC_DEVICE_COMPILE == 1 && (ALPAKA_LANG_CUDA || ALPAKA_COMP_HIP)
                            return __umul64hi(a, b);
#elif defined(__SIZEOF_INT128__)
                            return static_cast<uint64_t>((static_cast<__uint128_t>(a) * b) >> 64);
#else
                            auto const aLow = static_cast<uint32_t>(a);
                            auto const bLow = static_cast<uint32_t>(b);
                            auto const aHigh = a >> 32;
                            auto const bHigh = b >> 32;
                            auto const low = static_cast<uint64_t>(aLow) * bLow;
                            auto const mid1 = aHigh * bLow + (low >> 32);
                            auto const mid2 = aLow * bHigh + static_cast<uint32_t>(mid1);
                            return aHigh * bHigh + (mid1 >> 32) + (mid2 >> 32);
#endif
                        }

                        HDINLINE static uint32_t multiplyHigh(uint32_t a, uint64_t b)
                        {
#if PMACC_DEVICE_COMPILE == 1
                            // The one-word multiplier always has a 32-bit diff. Use widening 32-bit
                            // multiplies rather than a full 64-by-64 high multiply on the device.
                            auto const low = static_cast<uint64_t>(a) * static_cast<uint32_t>(b);
                            auto const middle
                                = static_cast<uint64_t>(a) * static_cast<uint32_t>(b >> 32) + (low >> 32);
                            return static_cast<uint32_t>(middle >> 32);
#else
                            return static_cast<uint32_t>(multiplyHigh(static_cast<uint64_t>(a), b));
#endif
                        }

                        // Exact floor(diff * bins / span) for 0 <= diff < span.
                        HDINLINE uint32_t operator()(DiffType diff) const
                        {
                            if constexpr(std::is_same_v<DiffType, uint64_t>)
                            {
                                if(fractionHigh != 0)
                                {
                                    // The high word of the 64 x 128 bit product, including the carry
                                    // from the middle word. The least significant word is not needed.
                                    auto const middle = diff * fractionHigh;
                                    auto const carry = middle + multiplyHigh(diff, fractionLow) < middle;
                                    return static_cast<uint32_t>(multiplyHigh(diff, fractionHigh) + carry);
                                }
                            }
                            auto const narrowDiff = static_cast<uint32_t>(diff);
                            return narrowDiff * whole + multiplyHigh(narrowDiff, fractionLow);
                        }
                    };

                    using Binning
                        = std::conditional_t<std::is_integral_v<T_Attribute>, IntegerBinning, FloatingBinning>;
                    Binning binning;

                    static Binning makeBinning(Range<T_Attribute> const& range, uint32_t bins)
                    {
                        if constexpr(std::is_integral_v<T_Attribute>)
                            return IntegerBinning::make(
                                static_cast<uint64_t>(range.max) - static_cast<uint64_t>(range.min),
                                bins);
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
                            using DiffType = typename IntegerBinning::DiffType;
                            auto const diff = static_cast<DiffType>(val) - static_cast<DiffType>(picRange.min);
                            return {true, binning(diff) + offset};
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
