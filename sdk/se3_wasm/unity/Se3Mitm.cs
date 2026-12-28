// Se3Mitm.cs — Unity C# wrapper for certified SE(3) MITM (modulo q ~ -q)
// Drop se3_mitm.dll (Windows), libse3_mitm.so (Linux/Android), or se3_mitm.wasm + Se3MitmWebGL.jslib (WebGL)
// into Assets/Plugins/. MIT License.

using System;
using System.Runtime.InteropServices;

namespace XenoAlgebraicJewels
{
    [StructLayout(LayoutKind.Sequential)]
    public struct Se3Pose
    {
        public double Qw, Qx, Qy, Qz;
        public double Tx, Ty, Tz;

        public Se3Pose(double qw, double qx, double qy, double qz, double tx, double ty, double tz)
        {
            Qw = qw; Qx = qx; Qy = qy; Qz = qz;
            Tx = tx; Ty = ty; Tz = tz;
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct Se3QueryResult
    {
        public int BestA;
        public int BestB;
        public uint BlocksOpened;
        public uint BlocksTotal;
        public double BestDist;
    }

    public sealed class Se3MitmIndex : IDisposable
    {
#if UNITY_WEBGL && !UNITY_EDITOR
        private const string LibName = "__Internal";
#else
        private const string LibName = "se3_mitm";
#endif
        [DllImport(LibName)]
        private static extern void se3_exp_twist(double[] xi6, out Se3Pose outPose);

        [DllImport(LibName)]
        private static extern void se3_compose(ref Se3Pose a, ref Se3Pose b, out Se3Pose outPose);

        [DllImport(LibName)]
        private static extern double se3_dist(ref Se3Pose a, ref Se3Pose b, double wRot, double wTrans);

        [DllImport(LibName)]
        private static extern IntPtr se3_index_build(
            Se3Pose[] aPoses, UIntPtr nA,
            Se3Pose[] bPoses, UIntPtr nB,
            UIntPtr blockSz, double wRot, double wTrans);

        [DllImport(LibName)]
        private static extern void se3_index_query(
            IntPtr idx, ref Se3Pose target, double wRot, double wTrans, out Se3QueryResult outRes);

        [DllImport(LibName)]
        private static extern void se3_index_free(IntPtr idx);

        private IntPtr _handle;
        private readonly double _wRot;
        private readonly double _wTrans;

        public Se3MitmIndex(Se3Pose[] posesA, Se3Pose[] posesB, int blockSize = 16, double wRot = 1.0, double wTrans = 1.0)
        {
            if (posesA == null || posesA.Length == 0) throw new ArgumentException("posesA empty");
            if (posesB == null || posesB.Length == 0) throw new ArgumentException("posesB empty");
            _wRot = wRot;
            _wTrans = wTrans;
            _handle = se3_index_build(
                posesA, (UIntPtr)posesA.Length,
                posesB, (UIntPtr)posesB.Length,
                (UIntPtr)blockSize, wRot, wTrans);
            if (_handle == IntPtr.Zero) throw new InvalidOperationException("se3_index_build returned NULL");
        }

        public static Se3Pose ExpTwist(double wx, double wy, double wz, double vx, double vy, double vz)
        {
            double[] xi = { wx, wy, wz, vx, vy, vz };
            se3_exp_twist(xi, out Se3Pose p);
            return p;
        }

        public static Se3Pose Compose(Se3Pose a, Se3Pose b)
        {
            se3_compose(ref a, ref b, out Se3Pose p);
            return p;
        }

        public static double Distance(Se3Pose a, Se3Pose b, double wRot = 1.0, double wTrans = 1.0)
            => se3_dist(ref a, ref b, wRot, wTrans);

        public Se3QueryResult Query(Se3Pose target)
        {
            if (_handle == IntPtr.Zero) throw new ObjectDisposedException(nameof(Se3MitmIndex));
            se3_index_query(_handle, ref target, _wRot, _wTrans, out Se3QueryResult res);
            return res;
        }

        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                se3_index_free(_handle);
                _handle = IntPtr.Zero;
            }
        }
    }
}
