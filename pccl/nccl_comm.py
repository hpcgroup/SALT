# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# This file is inspired by
#       https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/pynccl.py

import ctypes
import torch
import os
from .build_kernels import get_pccl_extension
# NCCL constants
NCCL_UNIQUE_ID_BYTES = 128
from torch._C import _nccl_version, _cuda_getDeviceCount

class ncclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * NCCL_UNIQUE_ID_BYTES)]


ncclComm_t = ctypes.c_void_p
buffer_type = ctypes.c_void_p

def get_platform():
    if torch.cuda.is_available():
        if torch.version.cuda is not None:
            return "cuda"
        elif torch.version.hip is not None:
            return "rocm"
    return "cpu"


class ncclDataTypeEnum:
    ncclInt8 = 0
    ncclChar = 0
    ncclUint8 = 1
    ncclInt32 = 2
    ncclInt = 2
    ncclUint32 = 3
    ncclInt64 = 4
    ncclUint64 = 5
    ncclFloat16 = 6
    ncclHalf = 6
    ncclFloat32 = 7
    ncclFloat = 7
    ncclFloat64 = 8
    ncclDouble = 8
    ncclBfloat16 = 9
    ncclNumTypes = 10

    @classmethod
    def from_torch(cls, dtype: torch.dtype) -> int:
        if dtype == torch.int8:
            return cls.ncclInt8
        if dtype == torch.uint8:
            return cls.ncclUint8
        if dtype == torch.int32:
            return cls.ncclInt32
        if dtype == torch.int64:
            return cls.ncclInt64
        if dtype == torch.float16:
            return cls.ncclFloat16
        if dtype == torch.float32:
            return cls.ncclFloat32
        if dtype == torch.float64:
            return cls.ncclFloat64
        if dtype == torch.bfloat16:
            return cls.ncclBfloat16
        raise ValueError(f"Unsupported dtype: {dtype}")


class ncclRedOpTypeEnum:
    ncclSum = 0
    ncclProd = 1
    ncclMax = 2
    ncclMin = 3
    ncclAvg = 4
    ncclNumOps = 5

    @classmethod
    def from_torch(cls, op: torch.distributed.ReduceOp) -> int:
        if op == torch.distributed.ReduceOp.SUM:
            return cls.ncclSum
        if op == torch.distributed.ReduceOp.PRODUCT:
            return cls.ncclProd
        if op == torch.distributed.ReduceOp.MAX:
            return cls.ncclMax
        if op == torch.distributed.ReduceOp.MIN:
            return cls.ncclMin
        if op == torch.distributed.ReduceOp.AVG:
            return cls.ncclAvg
        raise ValueError(f"Unsupported op: {op}")


# This class is used to handle the NCCL communicator creation and destruction
# and keeps a cache of communicators for each process group
class CommHandler:
    # Map from process group to a unique id (different from the NCCL unique id)
    process_group_to_idx = {}
    # Map from index to NCCL communicator
    idx_to_comm = {}
    # Number of communicators created
    num_comms = 0
    # NCCL library
    comm_lib = None

    @staticmethod
    def load_commlib():
        platform = get_platform()
        if platform == "cuda":
            CommHandler.comm_lib = ctypes.cdll.LoadLibrary("libnccl.so")
            CommHandler.num_comms = 0
        elif platform == "rocm":
            CommHandler.comm_lib = ctypes.cdll.LoadLibrary("librccl.so")
            CommHandler.num_comms = 0
        else:
            raise ValueError(f"Unsupported platform: {platform}")

    @staticmethod
    def create_communicator_from_process_group(
        process_group: torch.distributed.ProcessGroup,
    ) -> int:
        """
        Create a communicator from a process group and return the index
        of the communicator. If the communicator already exists, return
        the index of the existing communicator.
        Input:
            process_group: torch.distributed.ProcessGroup
        Output:
            idx: int
            The index of the communicator.
        """
        if CommHandler.comm_lib is None:
            CommHandler.load_commlib()

        if process_group not in CommHandler.process_group_to_idx:
            idx = CommHandler.num_comms
            CommHandler.num_comms += 1

            CommHandler.process_group_to_idx[process_group] = idx
            CommHandler.idx_to_comm[idx] = NCCLCommunicator(process_group)

        idx = CommHandler.process_group_to_idx[process_group]
        return idx
    
    @staticmethod
    def get_communicator_from_process_group(process_group: torch.distributed.ProcessGroup):
        idx = CommHandler.create_communicator_from_process_group(process_group)
        return CommHandler.idx_to_comm[idx]

    @staticmethod
    def get_communicator_from_idx(idx: int):
        """
        Get a communicator from an index.
        Input:
            idx: int - The index of the communicator created by
                       CommHandler.create_communicator_from_process_group.
        Output:
            comm: NCCLCommunicator - The communicator.
        """
        if CommHandler.comm_lib is None:
            raise RuntimeError(
                "NCCL lib not loaded. Call CommHandler.create_communicator_from_process_group with a process group first."  # noqa: E501
            )
        if idx not in CommHandler.idx_to_comm:
            raise RuntimeError(
                f"NCCL communicator with index {idx} not found. Call CommHandler.create_communicator_from_process_group with a process group first."  # noqa: E501
            )
        return CommHandler.idx_to_comm[idx]

    @staticmethod
    def get_comm_lib():
        if CommHandler.comm_lib is None:
            raise RuntimeError(
                "NCCL lib not loaded. Call CommHandler.load_commlib() first."
            )
        return CommHandler.comm_lib


# Communicator Class for NCCL and RCCL
class NCCLCommunicator:
    def __init__(self, process_group: torch.distributed.ProcessGroup):
        # The pybind NcclComm object owns and destroys the underlying handle.
        # Initialize this before any operation that can raise so __del__ is
        # also safe for partially constructed communicators.
        self.comm = None

        # rank = torch.distributed.get_rank(process_group)
        # nranks = torch.distributed.get_world_size(process_group)
        # device = torch.cuda.current_device()

        # if rank == 0:
        #     unique_id = self.get_unique_id()
        # else:
        #     unique_id = ncclUniqueId()

        # tensor = torch.ByteTensor(list(unique_id.internal)).to(device)
        # ranks = torch.distributed.get_process_group_ranks(process_group)
        # torch.distributed.broadcast(tensor, src=ranks[0], group=process_group)
        # byte_list = tensor.cpu().tolist()
        # for i, byte in enumerate(byte_list):
        #     unique_id.internal[i] = byte

        # self.initialize_comm(unique_id, nranks, rank, device)
        
        pccl_cpp = get_pccl_extension()
        self.rank = torch.distributed.get_rank(process_group)
        self.nranks = torch.distributed.get_world_size(process_group)
        device = torch.cuda.current_device()

        uid = pccl_cpp.get_nccl_unique_id()
        gpu_uid = uid.to(device)
        # Get the global rank of rank 0 within the process group
        group_src_rank = torch.distributed.get_global_rank(process_group, 0)
        torch.distributed.broadcast(gpu_uid, src=group_src_rank, group=process_group)
        torch.distributed.barrier(process_group)
        uid.copy_(gpu_uid.cpu())

        self.comm = pccl_cpp.NcclComm(uid, self.nranks, self.rank)

    def initialize_comm(
        self, unique_id: ncclUniqueId, nranks: int, rank: int, device: int
    ):
        self.comm = ncclComm_t()
        ret = CommHandler.get_comm_lib().ncclCommInitRank(
            ctypes.byref(self.comm),
            ctypes.c_int(nranks),
            unique_id,
            ctypes.c_int(rank),
        )
        self.check_nccl_error(ret, "ncclCommInitRank failed")
        # Debug: Check if communicator was properly initialized
        if self.comm.value is None or self.comm.value == 0:
            raise RuntimeError(f"NCCL communicator initialization failed: comm.value = {self.comm.value}")
        # Validate the communicator by calling ncclCommUserRank
        test_rank = ctypes.c_int()
        ret = CommHandler.get_comm_lib().ncclCommUserRank(self.comm, ctypes.byref(test_rank))
        self.check_nccl_error(ret, "Failed to validate NCCL communicator")
        

    def check_nccl_error(self, ret, msg="NCCL error"):
        if ret != 0:
            # Get error string
            CommHandler.get_comm_lib().ncclGetErrorString.restype = (
                ctypes.c_char_p
            )
            err_str = CommHandler.get_comm_lib().ncclGetErrorString(ret)
            raise RuntimeError(
                f"{msg}: {err_str.decode('utf-8')} (code {ret})"
            )

    def get_unique_id(self) -> ncclUniqueId:
        unique_id = ncclUniqueId()
        ret = CommHandler.get_comm_lib().ncclGetUniqueId(
            ctypes.byref(unique_id)
        )
        self.check_nccl_error(ret, "ncclGetUniqueId failed")
        return unique_id


    def all_reduce(
        self, tensor, stream=None, op=torch.distributed.ReduceOp.SUM
    ):
        if not tensor.is_cuda:
            raise ValueError("Tensor must be on CUDA/ROCm device")

        nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        nccl_op = ncclRedOpTypeEnum.from_torch(op)
        if stream is None:
            stream = torch.cuda.current_stream(tensor.device)
        ret = CommHandler.get_comm_lib().ncclAllReduce(
            buffer_type(tensor.data_ptr()),
            buffer_type(tensor.data_ptr()),
            ctypes.c_size_t(tensor.numel()),
            nccl_dtype,
            nccl_op,
            self.comm,
            ctypes.c_void_p(stream.cuda_stream),
        )
        self.check_nccl_error(ret, "ncclAllReduce failed")

    def my_all_to_all(self, output_tensor, input_tensor, stream=None):
        """
        Performs all-to-all communication using NCCL grouped operations.
        Each process sends data to every other process and receives data from every other process.
        
        Args:
            output_tensor: Output tensor where results will be stored
            input_tensor: Input tensor containing data to send
            stream: CUDA stream to use (optional)
        """
        if not input_tensor.is_cuda or not output_tensor.is_cuda:
            raise ValueError("Both input and output tensors must be on CUDA/ROCm device")
        
        if input_tensor.numel() != output_tensor.numel():
            raise ValueError("Input and output tensors must have the same number of elements")

        # Get number of ranks in this communicator
        nranks = ctypes.c_int()
        ret = CommHandler.get_comm_lib().ncclCommCount(self.comm, ctypes.byref(nranks))
        self.check_nccl_error(ret, "ncclCommCount failed")
        nranks = nranks.value

        # Get current rank
        rank = ctypes.c_int()
        ret = CommHandler.get_comm_lib().ncclCommUserRank(self.comm, ctypes.byref(rank))
        self.check_nccl_error(ret, "ncclCommUserRank failed")
        rank = rank.value

        total_elems = input_tensor.numel()
        if total_elems % nranks != 0:
            raise ValueError(f"Input tensor size ({total_elems}) must be divisible by number of ranks ({nranks})")
        
        block_size = total_elems // nranks
        
        if stream is None:
            stream = torch.cuda.current_stream(input_tensor.device)
            
        # Use NCCL grouped operations for optimal performance
        ret = CommHandler.get_comm_lib().ncclGroupStart()
        self.check_nccl_error(ret, "ncclGroupStart failed")
        
        try:
            for r in range(nranks):
                # Calculate pointers for send and receive
                send_offset = r * block_size * input_tensor.element_size()
                recv_offset = r * block_size * output_tensor.element_size()
                
                send_ptr = input_tensor.data_ptr() + send_offset
                recv_ptr = output_tensor.data_ptr() + recv_offset
                
                # Send block r to rank r
                ret = CommHandler.get_comm_lib().ncclSend(
                    buffer_type(send_ptr),
                    ctypes.c_size_t(block_size * input_tensor.element_size()),
                    ctypes.c_int(0),  # ncclInt8 for byte-level transfer
                    ctypes.c_int(r),
                    self.comm,
                    ctypes.c_void_p(stream.cuda_stream),
                )
                self.check_nccl_error(ret, f"ncclSend to rank {r} failed")
                
                # Receive block from rank r
                ret = CommHandler.get_comm_lib().ncclRecv(
                    buffer_type(recv_ptr),
                    ctypes.c_size_t(block_size * output_tensor.element_size()),
                    ctypes.c_int(0),  # ncclInt8 for byte-level transfer
                    ctypes.c_int(r),
                    self.comm,
                    ctypes.c_void_p(stream.cuda_stream),
                )
                self.check_nccl_error(ret, f"ncclRecv from rank {r} failed")
        
        finally:
            # Always call ncclGroupEnd even if there's an error
            ret = CommHandler.get_comm_lib().ncclGroupEnd()
            self.check_nccl_error(ret, "ncclGroupEnd failed")
    
    def get_comm_handle(self):
        if self.comm is None:
            raise RuntimeError("NCCL communicator is None")
        handle = self.comm.value
        if handle is None or handle == 0:
            raise RuntimeError(f"NCCL communicator handle is invalid: {handle}")
        return handle 

    def destroy(self):
        # Dropping the pybind shared_ptr runs NcclComm::~NcclComm(), which
        # calls ncclCommDestroy.  Passing that Python object to ctypes as if it
        # were a raw ncclComm_t is invalid.
        self.comm = None

    def __del__(self):
        self.destroy()
