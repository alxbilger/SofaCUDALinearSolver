/******************************************************************************
*                 SOFA, Simulation Open-Framework Architecture                *
*                    (c) 2006 INRIA, USTL, UJF, CNRS, MGH                     *
*                                                                             *
* This program is free software; you can redistribute it and/or modify it     *
* under the terms of the GNU Lesser General Public License as published by    *
* the Free Software Foundation; either version 2.1 of the License, or (at     *
* your option) any later version.                                             *
*                                                                             *
* This program is distributed in the hope that it will be useful, but WITHOUT *
* ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or       *
* FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License *
* for more details.                                                           *
*                                                                             *
* You should have received a copy of the GNU Lesser General Public License    *
* along with this program. If not, see <http://www.gnu.org/licenses/>.        *
*******************************************************************************
* Authors: The SOFA Team and external contributors (see Authors.txt)          *
*                                                                             *
* Contact information: contact@sofa-framework.org                             *
******************************************************************************/
#pragma once

#include <SofaCUDALinearSolver/utils.h>
#include <sofa/linearalgebra/BaseMatrix.h>
#include <sofa/type/vector.h>
#include <algorithm>
#include <cstring>

namespace sofacudalinearsolver
{

/**
 * Helper to compute result += fact * J * A^-1 * J^T with multi right-hand side solves.
 *
 * Only the non-empty rows of J are considered: J has one row per constraint of the whole scene,
 * but most of them usually do not involve the DoFs of a given linear solver.
 * The right-hand sides (columns of J^T) are processed by chunks to bound the memory used by the
 * dense n x chunk blocks.
 *
 * An optional column map allows to write the right-hand sides directly in a permuted ordering
 * (and to read the solutions in the same ordering): colMap[c] is the position of the DoF c in the
 * permuted system.
 */
template<class Real>
class JMInvJtMultiRHS
{
public:
    using Index = sofa::SignedIndex;

    /// Compact the non-empty rows of J (a sofa::linearalgebra::SparseMatrix) in CSR format
    template<class JMatrix>
    void setJ(const JMatrix& J)
    {
        m_rowIndex.clear();
        m_rowPtr.clear();
        m_cols.clear();
        m_values.clear();

        m_rowPtr.push_back(0);
        for (const auto& [row, line] : J)
        {
            if (line.empty())
                continue;
            m_rowIndex.push_back(static_cast<Index>(row));
            for (const auto& [col, value] : line)
            {
                m_cols.push_back(static_cast<Index>(col));
                m_values.push_back(static_cast<Real>(value));
            }
            m_rowPtr.push_back(static_cast<Index>(m_cols.size()));
        }
    }

    /// Number of non-empty rows of J, i.e. number of right-hand sides to solve
    std::size_t nbRHS() const { return m_rowIndex.size(); }

    /// Number of right-hand sides solved at once, so that a dense n x chunk block stays below a memory budget
    static std::size_t chunkSize(std::size_t n, std::size_t nbRHS)
    {
        constexpr std::size_t maxEntriesPerBlock = std::size_t(1) << 23; // 64 MB for double
        const std::size_t chunk = std::max<std::size_t>(1, maxEntriesPerBlock / std::max<std::size_t>(1, n));
        return std::min(chunk, nbRHS);
    }

    /// Fill the dense column-major n x (end - begin) block B with the rows [begin, end) of J (columns of J^T)
    void fillRHS(std::size_t begin, std::size_t end, std::size_t n, Real* B, const int* colMap) const
    {
        std::memset(B, 0, sizeof(Real) * n * (end - begin));
        for (std::size_t k = begin; k < end; ++k)
        {
            Real* column = B + (k - begin) * n;
            for (Index e = m_rowPtr[k]; e < m_rowPtr[k + 1]; ++e)
            {
                const Index c = colMap ? colMap[m_cols[e]] : m_cols[e];
                column[c] = m_values[e];
            }
        }
    }

    /**
     * Given X = A^-1 * B for the rows [begin, end) of J (dense column-major, n x (end - begin)),
     * accumulate result += fact * J * X. W = J A^-1 J^T is symmetric: only the pairs (i, j) with
     * i >= j are computed, and both (i, j) and (j, i) are added.
     */
    void accumulate(std::size_t begin, std::size_t end, std::size_t n, const Real* X, const int* colMap,
                    sofa::linearalgebra::BaseMatrix* result, SReal fact) const
    {
        const std::size_t m = nbRHS();
        for (std::size_t j = begin; j < end; ++j)
        {
            const Real* column = X + (j - begin) * n;
            const Index rj = m_rowIndex[j];
            for (std::size_t i = j; i < m; ++i)
            {
                Real acc = 0;
                for (Index e = m_rowPtr[i]; e < m_rowPtr[i + 1]; ++e)
                {
                    const Index c = colMap ? colMap[m_cols[e]] : m_cols[e];
                    acc += m_values[e] * column[c];
                }
                const SReal value = fact * acc;
                const Index ri = m_rowIndex[i];
                result->add(ri, rj, value);
                if (i != j)
                {
                    result->add(rj, ri, value);
                }
            }
        }
    }

private:
    sofa::type::vector<Index> m_rowIndex; ///< index in J of each non-empty row
    sofa::type::vector<Index> m_rowPtr;
    sofa::type::vector<Index> m_cols;
    sofa::type::vector<Real> m_values;
};

/// Growable page-locked host buffer (faster host <-> device transfers)
template<class T>
class PinnedHostBuffer
{
public:
    PinnedHostBuffer() = default;
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    ~PinnedHostBuffer() { if (m_data) cudaFreeHost(m_data); }

    T* reserve(std::size_t size)
    {
        if (size > m_capacity)
        {
            if (m_data) checkCudaErrors(cudaFreeHost(m_data));
            checkCudaErrors(cudaMallocHost(reinterpret_cast<void**>(&m_data), sizeof(T) * size));
            m_capacity = size;
        }
        return m_data;
    }

private:
    T* m_data { nullptr };
    std::size_t m_capacity { 0 };
};

/// Growable device buffer
template<class T>
class DeviceBuffer
{
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (m_data) cudaFree(m_data); }

    T* reserve(std::size_t size)
    {
        if (size > m_capacity)
        {
            if (m_data) checkCudaErrors(cudaFree(m_data));
            checkCudaErrors(cudaMalloc(reinterpret_cast<void**>(&m_data), sizeof(T) * size));
            m_capacity = size;
        }
        return m_data;
    }

private:
    T* m_data { nullptr };
    std::size_t m_capacity { 0 };
};

/// Inverse of a permutation: perm[i] = c (position i of the permuted system holds DoF c) => inverse[c] = i
inline void invertPermutation(const sofa::type::vector<int>& perm, sofa::type::vector<int>& inverse)
{
    inverse.resize(perm.size());
    for (std::size_t i = 0; i < perm.size(); ++i)
    {
        inverse[perm[i]] = static_cast<int>(i);
    }
}

} // namespace sofacudalinearsolver
